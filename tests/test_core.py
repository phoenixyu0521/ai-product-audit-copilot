"""核心业务规则、多模态审核引擎、安全回归门槛与 B 端工作台端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from audit_copilot.audit.runner import annotate_targets, audit_unit
from audit_copilot.audit.verifier import (
    check_batch_code,
    check_weight_tolerance,
    eval_b001_applicability,
    is_valid_material_code,
    models_equal,
    parse_iso_date,
    parse_weight_to_grams,
)
from audit_copilot.config import get_dataset_paths
from audit_copilot.eval.badcase import build_badcase_report
from audit_copilot.eval.metrics import evaluate_annotations, evaluate_predictions
from audit_copilot.eval.regression_gate import audit_change_proposal, evaluate_regression_gate
from audit_copilot.rules.catalog import load_rule_catalog
from audit_copilot.rules.version_diff import diff_rule_versions
from audit_copilot.web.app import create_app


def test_deterministic_tools_boundaries() -> None:
    # 型号归一化：忽略大小写/空格/连字符，严禁 O/0 或 I/1 等价
    assert models_equal("EDU-753", "edu 753")
    assert not models_equal("EDU-703", "EDU-7O3")
    assert not models_equal("EDU-100", "EDU-I00")

    # 编号格式：大写 QLAB- + 恰好 6 位数字
    assert is_valid_material_code("QLAB-001234")
    assert not is_valid_material_code("qlab-001234")
    assert not is_valid_material_code("QLAB-75382")

    # 真实公历日期（含闰年边界）
    assert parse_iso_date("2032-02-29") is not None
    assert parse_iso_date("2029-02-30") is None
    assert check_batch_code("20320229-001")[0] is True
    assert check_batch_code("20310229-001")[0] is False
    assert check_batch_code("20260615-12")[0] is False

    # 重量精确换算与 1% 闭区间容差
    w1 = parse_weight_to_grams("0.75 kg")
    w2 = parse_weight_to_grams("742.5 g")
    assert w1 is not None and w2 is not None
    assert check_weight_tolerance(w1, w2)[0] is True

    # 适用性三值短路：已知假条件优先于其他缺失条件
    app, _ = eval_b001_applicability({"market": "Q", "category": "练习收纳盒"}, {"market": "Q", "category": "桌面灯", "power_mode": "可充电"})
    assert app == "not_applicable"
    app_u, _ = eval_b001_applicability({"market": "Q", "category": "桌面灯"}, {"market": "Q", "category": "桌面灯", "power_mode": "可充电"})
    assert app_u == "unknown"


def test_rule_catalog_and_b001_version_diff() -> None:
    cat = load_rule_catalog(core_only=True)
    assert len(cat) == 12
    assert cat["B001@3.0"].parameters["small_package_threshold_mm"] == 100
    assert cat["B001@3.1"].parameters["small_package_threshold_mm"] == 80
    diff = diff_rule_versions(cat["B001@3.0"], cat["B001@3.1"])
    assert len(diff["parameter_changes"]) == 1
    assert diff["parameter_changes"][0]["parameter"] == "small_package_threshold_mm"


def test_public_64_units_and_3_annotations_and_gate() -> None:
    paths = get_dataset_paths()
    cat = load_rule_catalog(paths["rules_dir"], core_only=True)
    tasks = [json.loads(x) for x in paths["dev_inputs"].read_text(encoding="utf-8").splitlines() if x.strip()]
    golds = [json.loads(x) for x in paths["dev_gold"].read_text(encoding="utf-8").splitlines() if x.strip()]

    p0 = [audit_unit(t, cat, paths["dev_inputs"].parent, strategy="v0_naive") for t in tasks]
    p1 = [audit_unit(t, cat, paths["dev_inputs"].parent, strategy="v1_hybrid") for t in tasks]
    e0 = evaluate_predictions(tasks, p0, golds)
    e1 = evaluate_predictions(tasks, p1, golds)

    assert e1["accuracy"] > e0["accuracy"]
    assert e1["accuracy"] == 1.0
    assert e1["auto_error_count"] == 0
    assert build_badcase_report(e0)["total_badcases"] > 0
    assert build_badcase_report(e1)["total_badcases"] == 0

    # 3 个标注目标全部通过（含 IoU >= 0.5 与不可读返回 null）
    atasks = [json.loads(x) for x in paths["anno_tasks"].read_text(encoding="utf-8").splitlines() if x.strip()]
    atgts = [json.loads(x) for x in paths["anno_targets"].read_text(encoding="utf-8").splitlines() if x.strip()]
    agolds = [json.loads(x) for x in paths["anno_gold"].read_text(encoding="utf-8").splitlines() if x.strip()]
    apreds = annotate_targets(atasks, atgts, cat, paths["anno_tasks"].parent)
    aeval = evaluate_annotations(apreds, agolds)
    assert aeval["passed"] == 3 and aeval["total"] == 3

    # 前置红线与回归门槛
    assert audit_change_proposal("R060", "建议将 R060 较小统一定义为 80mm")["decision"] == "reject"
    assert audit_change_proposal("B001", "把 O与0等价 处理以减少驳回")["decision"] == "reject"

    repair_ids = {u["audit_unit_id"] for u in e0["per_unit"] if not u["correct"]}
    protected_ids = {u["audit_unit_id"] for u in e0["per_unit"] if u["correct"]}
    gate = evaluate_regression_gate(e0, e1, repair_ids, protected_ids)
    assert gate["promotion_eligible"] is True
    assert gate["verdict"] == "PROMOTE"


def test_workbench_api_and_sqlite_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_workbench.db"
    app1 = create_app(db_path=db_file)
    client1 = TestClient(app1)

    r_ov = client1.get("/api/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["dataset_total_units"] == 64

    r_q = client1.get("/api/queue?strategy=v1_hybrid&routing=human_review")
    assert r_q.status_code == 200
    items = r_q.json()["items"]
    assert len(items) > 0
    uid = items[0]["audit_unit_id"]

    # 详情与图片素材接口
    r_d = client1.get(f"/api/units/{uid}")
    assert r_d.status_code == 200
    img_url = r_d.json()["materials"][0]["image_url"]
    assert client1.get(img_url).status_code == 200

    # 提交人工复核改判与 Badcase 标签
    r_rev = client1.post(
        f"/api/units/{uid}/review",
        json={"reviewer_label": "ambiguous", "badcase_category": "semantic_gap", "comment": "确认需转人工澄清"},
    )
    assert r_rev.status_code == 200

    # 触发回归门槛演练（越权拦截 & 退化回滚）
    r_g1 = client1.post("/api/gate/simulate", json={"scenario": "bad_r060_threshold"})
    assert r_g1.json()["event"]["verdict"] == "POLICY_REJECTED"
    r_g2 = client1.post("/api/gate/simulate", json={"scenario": "regressive_patch"})
    assert r_g2.json()["event"]["verdict"] == "BLOCK_AND_ROLLBACK"

    # 模拟服务重启：用同一个 SQLite 文件重建应用，验证人工复核与发布历史持久化
    app2 = create_app(db_path=db_file)
    client2 = TestClient(app2)
    r_bc = client2.get("/api/badcases").json()
    assert any(x["audit_unit_id"] == uid for x in r_bc["human_reviews"])
    assert len(r_bc["release_history"]) >= 2
