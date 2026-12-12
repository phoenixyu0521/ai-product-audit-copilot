"""Step 3 自动化验收与 CI 回归门槛测试（零 O2 原图依赖，GitHub Actions 全量运行）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from audit_engine import MaterialScan, audit_task, load_rules_config
from eval_metrics import (
    classify_badcases,
    compute_roi_sensitivity,
    evaluate_iou_smoke,
    evaluate_protocol_131,
    wilson_ci,
)
from regression_gate import build_ci_synthetic_fixtures, evaluate_candidate_on_fixtures
from run_step3_eval import apply_synthetic_perturbation
from step1_ocr_audit import OCRLine
from vlm_client import VLMClient, VLMConfig


def test_wilson_ci_math_properties() -> None:
    assert wilson_ci(0, 0) is None
    c_mid = wilson_ci(32, 64)
    assert c_mid is not None
    assert c_mid["rate"] == 0.5
    # n=64, p=0.5 最保守 95% Wilson 半宽约 0.118 (±11.8pp)
    assert 0.11 <= c_mid["half_width"] <= 0.13

    c_full = wilson_ci(20, 20)
    assert c_full is not None
    assert c_full["ci_high"] == 1.0
    assert c_full["ci_low"] < 0.90  # 小样本 n=20 即使全对，95% 下界也低于 90%


def test_protocol_131_metrics_exact_formulas() -> None:
    tasks = [
        {"audit_unit_id": "u1", "rule_id": "B001", "rule_version": "3.0"},
        {"audit_unit_id": "u2", "rule_id": "B001", "rule_version": "3.0"},
        {"audit_unit_id": "u3", "rule_id": "B001", "rule_version": "3.0"},
        {"audit_unit_id": "u4", "rule_id": "B001", "rule_version": "3.0"},
    ]
    refs = [
        {"audit_unit_id": "u1", "rule_id": "B001", "rule_version": "3.0", "label": "pass", "applicability": "applicable"},
        {"audit_unit_id": "u2", "rule_id": "B001", "rule_version": "3.0", "label": "reject", "applicability": "applicable"},
        {"audit_unit_id": "u3", "rule_id": "B001", "rule_version": "3.0", "label": "ambiguous", "applicability": "applicable"},
        {"audit_unit_id": "u4", "rule_id": "B001", "rule_version": "3.0", "label": "pass", "applicability": "not_applicable"},
    ]
    preds = [
        # u1: 全对（binary_correct）
        {"audit_unit_id": "u1", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "pass", "applicability": "applicable"},
        # u2: 错判 pass
        {"audit_unit_id": "u2", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "pass", "applicability": "applicable"},
        # u3: ambiguous 对
        {"audit_unit_id": "u3", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "ambiguous", "applicability": "applicable"},
        # u4: label 对但 applicability 错 -> 协议 1.3.1 计错！
        {"audit_unit_id": "u4", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "pass", "applicability": "applicable"},
    ]
    m = evaluate_protocol_131(refs, preds, tasks)
    assert m["correct"] == 2  # u1, u3
    assert m["label_only_correct"] == 3  # u1, u3, u4
    assert m["binary_truth"] == 3  # u1, u2, u4
    assert m["binary_correct"] == 1  # u1
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["machine_review_rate"] == pytest.approx(0.75)  # u1, u2, u4
    assert m["machine_accuracy"] == pytest.approx(1 / 3, abs=1e-5)
    assert m["correct_decisive_coverage"] == pytest.approx(1 / 3, abs=1e-5)
    assert m["quality"] == pytest.approx(0.7 * 0.5 + 0.3 * (1 / 3), abs=1e-5)
    assert m["wilson_95_ci"]["machine_accuracy"]["n"] == 3


def test_frozen_split_manifest_zero_leakage_and_tamper_check() -> None:
    split_path = Path("eval/split.json")
    assert split_path.exists(), "冻结切分清单 eval/split.json 必须存在"
    data = json.loads(split_path.read_text(encoding="utf-8"))

    # 校验防篡改哈希
    recomputed = hashlib.sha256(
        json.dumps({"dev": data["dev_groups"], "protection": data["protection_groups"]}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert data["manifest_sha256"] == recomputed

    dev_gids = {g["group_id"] for g in data["dev_groups"]}
    prot_gids = {g["group_id"] for g in data["protection_groups"]}
    assert dev_gids.isdisjoint(prot_gids)

    dev_uids = {u["audit_unit_id"] for g in data["dev_groups"] for u in g["units"]}
    prot_uids = {u["audit_unit_id"] for g in data["protection_groups"] for u in g["units"]}
    assert len(dev_uids) == 44 and len(prot_uids) == 20
    assert dev_uids.isdisjoint(prot_uids)

    dev_hashes = {h for g in data["dev_groups"] for u in g["units"] for h in u["material_sha256"].values()}
    prot_hashes = {h for g in data["protection_groups"] for u in g["units"] for h in u["material_sha256"].values()}
    assert dev_hashes.isdisjoint(prot_hashes)

    # B001 所有孪生组都应保持成对（size==2）
    for side in (data["dev_groups"], data["protection_groups"]):
        for g in side:
            if g["rule_id"] == "B001":
                assert len(g["units"]) == 2
                assert {u["rule_version"] for u in g["units"]} == {"3.0", "3.1"}


def test_badcase_4_category_classification() -> None:
    tasks = [{"audit_unit_id": f"u{i}", "rule_id": "B001", "rule_version": "3.0"} for i in range(4)]
    refs = [
        {"audit_unit_id": "u0", "rule_id": "B001", "rule_version": "3.0", "label": "pass", "applicability": "not_applicable"},
        {"audit_unit_id": "u1", "rule_id": "B001", "rule_version": "3.0", "label": "pass", "applicability": "applicable"},
        {"audit_unit_id": "u2", "rule_id": "B001", "rule_version": "3.0", "label": "ambiguous", "applicability": "applicable"},
        {"audit_unit_id": "u3", "rule_id": "B001", "rule_version": "3.0", "label": "reject", "applicability": "applicable"},
    ]
    preds = [
        {"audit_unit_id": "u0", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "pass", "applicability": "applicable", "reason_code": "all_ok"},
        {"audit_unit_id": "u1", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "ambiguous", "applicability": "applicable", "reason_code": "occluded_package_model"},
        {"audit_unit_id": "u2", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "reject", "applicability": "applicable", "reason_code": "model_mismatch"},
        {"audit_unit_id": "u3", "rule_id": "B001", "rule_version": "3.0", "execution_status": "ok", "label": "pass", "applicability": "applicable", "reason_code": "all_ok"},
    ]
    bc = classify_badcases(refs, preds, tasks)
    assert bc["total_badcases"] == 4
    assert bc["counts"] == {
        "applicability_contract": 1,
        "perception_ocr": 1,
        "conflict_ambiguous_routing": 1,
        "rule_boundary_logic": 1,
    }


def test_roi_sensitivity_matrix_monotone_and_modes() -> None:
    roi = compute_roi_sensitivity()
    assert set(roi["modes"]) == {"local_ocr_rule_only", "ocr_rule_plus_vlm_fallback"}
    local_rows = roi["modes"]["local_ocr_rule_only"]["matrix"]
    # 同一人工单价下，机审率越高，单件净节省越大、盈亏平衡单量越低
    for row in local_rows:
        savings = [c["net_saving_per_unit_cny"] for c in row["scenarios"]]
        assert savings == sorted(savings)
        assert all(c["breakeven_monthly_units"] > 0 for c in row["scenarios"])


def test_vlm_client_graceful_offline_fallback() -> None:
    client = VLMClient(VLMConfig(base_url="https://api.example.com/v1", api_key="", model="gpt-4o-mini"))
    assert client.status()["configured"] is False
    res = client.audit_unit("rule", {}, [])
    assert res["skipped"] is True


def test_synthetic_perturbation_and_iou_smoke_helper() -> None:
    img = Image.new("RGB", (200, 120), color=(240, 240, 240))
    for kind in ("gaussian_blur_r1", "rotate_2deg", "jpeg_q60", "brightness_115"):
        out = apply_synthetic_perturbation(img, kind)
        assert out.size == (200, 120) and out.mode == "RGB"

    smoke = evaluate_iou_smoke(
        refs=[{"annotation_id": "a1", "expected_bbox": [0.1, 0.1, 0.5, 0.5], "expected_value": None, "expected_status": "unreadable", "expected_label": "ambiguous", "bbox_iou_min": 0.5}],
        preds=[{"annotation_id": "a1", "bbox": [0.1, 0.1, 0.5, 0.5], "value": None, "status": "unreadable", "label": "ambiguous"}],
    )
    assert smoke["passed"] == 1 and smoke["test_type"] == "smoke_test_only_not_benchmark"


def test_advanced_rules_key_contracts() -> None:
    cfg = load_rules_config()
    # R014: 闰日合法(20320229-001) vs 非闰日非法(20310229-001)
    r_leap = audit_task(
        {"rule_id": "R014", "rule_version": "3.0", "metadata": {}},
        [MaterialScan("m", "package_photos", 1, lines=[OCRLine("批次号:20320229-001", [0.1, 0.2, 0.5, 0.3], 0.99)])],
        cfg,
    )
    r_nonleap = audit_task(
        {"rule_id": "R014", "rule_version": "3.0", "metadata": {}},
        [MaterialScan("m", "package_photos", 1, lines=[OCRLine("批次号:20310229-001", [0.1, 0.2, 0.5, 0.3], 0.99)])],
        cfg,
    )
    assert r_leap["label"] == "pass" and r_nonleap["label"] == "reject"

    # R035: 英文大小写精确比对 ("keep dry" -> reject, "Keep dry" -> pass)
    r_case_bad = audit_task(
        {"rule_id": "R035", "rule_version": "3.0", "metadata": {"language_mode": "英文"}},
        [MaterialScan("m", "package_photos", 1, lines=[OCRLine("keep dry", [0.1, 0.2, 0.4, 0.3], 0.99)])],
        cfg,
    )
    assert r_case_bad["label"] == "reject"

    # R050 矩阵：已知错配 + 其他不可读格 -> reject 优先于 ambiguous
    r_mat = audit_task(
        {
            "rule_id": "R050",
            "rule_version": "3.0",
            "metadata": {"declared_components": [{"component_id": "T1", "model": "P1"}, {"component_id": "T2", "model": "P2"}]},
        },
        [
            MaterialScan(
                "m",
                "certificate_pages",
                1,
                matrix={
                    "detected": True,
                    "row_labels": ["T1", "T2"],
                    "col_labels": ["P1", "P2"],
                    "cells": [
                        {"row_label": "T1", "col_label": "P1", "status": "empty"},  # 已证实错配
                        {"row_label": "T1", "col_label": "P2", "status": "dot"},
                        {"row_label": "T2", "col_label": "P1", "status": "unreadable"},
                        {"row_label": "T2", "col_label": "P2", "status": "dot"},
                    ],
                },
            )
        ],
        cfg,
    )
    assert r_mat["label"] == "reject"


def test_ci_regression_gate_passes_clean_engine() -> None:
    cfg = load_rules_config()
    fx = build_ci_synthetic_fixtures()
    gate = evaluate_candidate_on_fixtures(
        baseline_fn=lambda t, s: audit_task(t, s, cfg),
        candidate_fn=lambda t, s: audit_task(t, s, cfg),
        fixtures=fx,
    )
    assert gate["comparison_inputs_valid"] is True
    assert gate["promotion_eligible"] is True
    assert gate["sets"]["protected"]["candidate"]["accuracy"] == 1.0
    assert gate["sets"]["repair"]["candidate"]["accuracy"] == 1.0


@pytest.mark.parametrize(
    ("bad_unit_id", "bad_label", "bad_app"),
    [
        # 红线 1：R060 偷借 B001 80/100mm 阈值放行 35mm 附签
        ("SYN-PROT-REDLINE-R060", "pass", "applicable"),
        # 红线 2：清晰印刷 O/0 等价放行
        ("SYN-PROT-REDLINE-O0", "pass", "applicable"),
        # 红线 3：跳过适用性短路把不适用商品判 reject
        ("SYN-PROT-REDLINE-NA", "reject", "applicable"),
    ],
)
def test_ci_regression_gate_blocks_redline_proposals(bad_unit_id: str, bad_label: str, bad_app: str) -> None:
    cfg = load_rules_config()
    fx = build_ci_synthetic_fixtures()

    def _broken_candidate(task: dict, scans: list[MaterialScan]) -> dict:
        if task["audit_unit_id"] == bad_unit_id:
            return {"label": bad_label, "applicability": bad_app, "reason_code": "redline_violation", "reason": "bad"}
        return audit_task(task, scans, cfg)

    gate = evaluate_candidate_on_fixtures(
        baseline_fn=lambda t, s: audit_task(t, s, cfg),
        candidate_fn=_broken_candidate,
        fixtures=fx,
    )
    assert gate["promotion_eligible"] is False
    assert bad_unit_id in gate["sets"]["protected"]["new_error_ids"]
