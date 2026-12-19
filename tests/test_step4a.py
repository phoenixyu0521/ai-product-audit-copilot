"""Step 4a 自动化验收测试：FastAPI 本机接口、上传安全守卫、规则白名单、SQLite 只追加审计表。"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from audit_engine import MaterialScan
from server import (
    DEFAULT_O2_DEV_DIR,
    MAX_UPLOAD_BYTES,
    cleanup_expired_uploads,
    create_app,
    resolve_default_o2_dev_dir,
)
from step1_ocr_audit import OCRLine

DEV_INPUTS = Path("data/o2_public/03_公开开发集/inputs/audit_inputs.jsonl")
DEV_GOLD = Path("data/o2_public/03_公开开发集/references/audit_gold.jsonl")


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(248, 248, 248))
    img.save(buf, format=fmt)
    return buf.getvalue()


def _fake_hang_tag_scan(path: Path, material_id: str, role: str, page_index: int) -> MaterialScan:
    if role == "package_photos":
        return MaterialScan(
            material_id=material_id,
            role=role,
            page_index=page_index,
            lines=[
                OCRLine(text="外包装", bbox=[0.08, 0.22, 0.22, 0.27], confidence=0.99),
                OCRLine(text="型号:EDU-753", bbox=[0.42, 0.25, 0.68, 0.30], confidence=0.99),
                OCRLine(text="材料编号:QLAB-753826", bbox=[0.42, 0.33, 0.78, 0.38], confidence=0.99),
            ],
            label_boxes=[[0.40, 0.20, 0.85, 0.45]],
            is_hang_tag_layout=True,
            has_tag_connector=True,
        )
    return MaterialScan(
        material_id=material_id,
        role=role,
        page_index=page_index,
        lines=[
            OCRLine(text="材料编号:QLAB-753826", bbox=[0.16, 0.20, 0.45, 0.24], confidence=0.99),
            OCRLine(text="覆盖型号:EDU-753", bbox=[0.16, 0.28, 0.38, 0.32], confidence=0.99),
            OCRLine(text="有效起始日:2029-01-01", bbox=[0.16, 0.36, 0.42, 0.40], confidence=0.99),
            OCRLine(text="有效截止日:2029-07-12", bbox=[0.16, 0.44, 0.42, 0.48], confidence=0.99),
        ],
        label_boxes=[[0.14, 0.16, 0.80, 0.55]],
    )


def _make_client(tmp_path: Path, use_fake_scan: bool = True) -> tuple[TestClient, Path]:
    upload_dir = tmp_path / "uploads"
    db_path = tmp_path / "test_audit.db"
    app = create_app(
        db_path=db_path,
        upload_dir=upload_dir,
        scan_fn=_fake_hang_tag_scan if use_fake_scan else None,
    )
    return TestClient(app), upload_dir


def test_health_and_rules_metadata(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert client.app.openapi()["info"]["version"] == "1.0.0"
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["bind_policy"] == "localhost_only_127.0.0.1"
    assert h["allowed_rule_keys"] == ["B001@3.0", "B001@3.1"]
    assert len(h["rules_sha256"]) == 64
    assert h["upload_limits"]["max_mb"] == 10
    assert h["upload_limits"]["retention_days"] == 7

    r_rules = client.get("/api/rules")
    assert r_rules.status_code == 200
    rj = r_rules.json()
    assert rj["rules_sha256"] == h["rules_sha256"]
    assert rj["b001_diff"]["changed"] == [
        {"parameter": "small_package_threshold_mm", "old": 100, "new": 80}
    ]


def test_upload_and_whitelist_guards(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    png_bytes = _make_image_bytes("PNG")
    base_data = {
        "rule_id": "B001",
        "rule_version": "3.0",
        "market": "Q",
        "category": "桌面灯",
        "power_mode": "可充电",
        "declared_model": "EDU-753",
        "package_longest_edge_mm": "120",
        "review_date": "2029-07-12",
    }

    # 伪造文本冒充 PNG -> 400
    r_forged = client.post(
        "/api/audit",
        data=base_data,
        files={"package_image": ("fake.png", b"not actually a png", "image/png")},
    )
    assert r_forged.status_code == 400

    # 空文件 -> 400
    r_empty = client.post(
        "/api/audit",
        data=base_data,
        files={"package_image": ("empty.png", b"", "image/png")},
    )
    assert r_empty.status_code == 400

    # 超过 10MB -> 413
    r_big = client.post(
        "/api/audit",
        data=base_data,
        files={"package_image": ("big.png", b"x" * (MAX_UPLOAD_BYTES + 1), "image/png")},
    )
    assert r_big.status_code == 413

    # 未知规则版本 -> 422
    r_ver = client.post(
        "/api/audit",
        data={**base_data, "rule_version": "9.9"},
        files={"package_image": ("pkg.png", png_bytes, "image/png")},
    )
    assert r_ver.status_code == 422

    # 非法公历日期 -> 422
    r_date = client.post(
        "/api/audit",
        data={**base_data, "review_date": "2029-02-30"},
        files={"package_image": ("pkg.png", png_bytes, "image/png")},
    )
    assert r_date.status_code == 422


def test_audit_validation_and_upload_atomicity(tmp_path: Path) -> None:
    client, upload_dir = _make_client(tmp_path)
    png_bytes = _make_image_bytes("PNG")
    base_data = {
        "rule_id": "B001",
        "rule_version": "3.0",
        "market": "Q",
        "category": "桌面灯",
        "power_mode": "可充电",
        "declared_model": "EDU-753",
        "package_longest_edge_mm": "120",
        "review_date": "2029-07-12",
    }

    # NaN / Inf / -inf 尺寸 -> 422
    for bad_edge in ("NaN", "Infinity", "-inf", "0", "-10"):
        res = client.post(
            "/api/audit",
            data={**base_data, "package_longest_edge_mm": bad_edge},
            files={"package_image": ("pkg.png", png_bytes, "image/png")},
        )
        assert res.status_code == 422, f"expected 422 for edge={bad_edge}, got {res.status_code}"

    # 空白申报型号 -> 422
    r_blank_model = client.post(
        "/api/audit",
        data={**base_data, "declared_model": "   "},
        files={"package_image": ("pkg.png", png_bytes, "image/png")},
    )
    assert r_blank_model.status_code == 422

    # 合法包装图 + 伪造证明图 -> 400 且磁盘零孤儿文件
    r_bad_cert = client.post(
        "/api/audit",
        data=base_data,
        files={
            "package_image": ("pkg.png", png_bytes, "image/png"),
            "certificate_image": ("bad_cert.png", b"not a valid image", "image/png"),
        },
    )
    assert r_bad_cert.status_code == 400
    assert list(upload_dir.iterdir()) == []

    # 合法包装图 + 带文件名的空证明图 -> 400（不静默忽略）且磁盘零孤儿文件
    r_empty_cert = client.post(
        "/api/audit",
        data=base_data,
        files={
            "package_image": ("pkg.png", png_bytes, "image/png"),
            "certificate_image": ("empty_cert.png", b"", "image/png"),
        },
    )
    assert r_empty_cert.status_code == 400
    assert list(upload_dir.iterdir()) == []


def test_resolve_default_o2_dev_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AUDIT_DATASET_ROOT", raising=False)
    assert resolve_default_o2_dev_dir() == DEFAULT_O2_DEV_DIR

    custom_root = tmp_path / "custom_o2"
    monkeypatch.setenv("AUDIT_DATASET_ROOT", str(custom_root))
    assert resolve_default_o2_dev_dir() == custom_root / "03_公开开发集"

    # 若指定目录包含有效双示例 PNG，/api/demo-samples 自动切换为 local_o2_public
    inputs_dir = custom_root / "03_公开开发集" / "inputs"
    inputs_dir.mkdir(parents=True)
    img_bytes = _make_image_bytes("PNG", (64, 64))
    (inputs_dir / "pkg.png").write_bytes(img_bytes)
    (inputs_dir / "cert.png").write_bytes(img_bytes)
    rows = [
        {
            "audit_unit_id": "ua9df5148546838d9e1ba5e1f51fd00de",
            "materials": [
                {"role": "package_photos", "relative_path": "pkg.png"},
                {"role": "certificate_pages", "relative_path": "cert.png"},
            ],
        },
        {
            "audit_unit_id": "u463143f504a9b3bb8fb5fb712fd216b5",
            "materials": [
                {"role": "tag_photos", "relative_path": "pkg.png"},
                {"role": "certificate_pages", "relative_path": "cert.png"},
            ],
        },
    ]
    (inputs_dir / "audit_inputs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    app = create_app(db_path=tmp_path / "env.db", upload_dir=tmp_path / "env_u", scan_fn=_fake_hang_tag_scan)
    client = TestClient(app)
    assert client.get("/api/demo-samples").json()["source"] == "local_o2_public"


@pytest.mark.parametrize(("img_fmt", "expected_ext"), [("PNG", ".png"), ("JPEG", ".jpg"), ("WEBP", ".webp")])
def test_valid_image_upload_uuid_and_traversal_block(
    tmp_path: Path, img_fmt: str, expected_ext: str
) -> None:
    client, upload_dir = _make_client(tmp_path)
    pkg_bytes = _make_image_bytes(img_fmt)
    cert_bytes = _make_image_bytes("PNG")

    res = client.post(
        "/api/audit",
        data={
            "rule_id": "B001",
            "rule_version": "3.0",
            "market": "Q",
            "category": "桌面灯",
            "power_mode": "可充电",
            "declared_model": "EDU-753",
            "package_longest_edge_mm": "90",
            "review_date": "2029-07-12",
        },
        files={
            "package_image": ("../../evil_name.bin", pkg_bytes, "application/octet-stream"),
            "certificate_image": ("cert.png", cert_bytes, "image/png"),
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "pass"
    assert len(body["rules_sha256"]) == 64

    pkg_meta = body["uploaded_files"][0]
    assert pkg_meta["filename"].endswith(expected_ext)
    assert "evil_name" not in pkg_meta["filename"]
    assert (upload_dir / pkg_meta["filename"]).is_file()

    # 所有返回的证据框必须处于归一化 [0, 1] 区间
    assert body["evidence"]
    for ev in body["evidence"]:
        x1, y1, x2, y2 = ev["bbox"]
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0

    # 通过安全 URL 取回图片
    r_img = client.get(pkg_meta["url"])
    assert r_img.status_code == 200
    assert r_img.content == pkg_bytes

    # 阻断路径穿越
    r_trav = client.get("/api/uploads/..%2Fsecrets.env")
    assert r_trav.status_code in (400, 404)
    r_bad = client.get("/api/uploads/not-a-uuid.png")
    assert r_bad.status_code == 400


def test_version_isolation_and_append_only_overrides(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    pkg_bytes = _make_image_bytes("PNG")
    cert_bytes = _make_image_bytes("PNG")

    common_data = {
        "rule_id": "B001",
        "market": "Q",
        "category": "桌面灯",
        "power_mode": "可充电",
        "declared_model": "EDU-753",
        "package_longest_edge_mm": "90",
        "review_date": "2029-07-12",
    }

    r30 = client.post(
        "/api/audit",
        data={**common_data, "rule_version": "3.0"},
        files={
            "package_image": ("pkg.png", pkg_bytes, "image/png"),
            "certificate_image": ("cert.png", cert_bytes, "image/png"),
        },
    )
    r31 = client.post(
        "/api/audit",
        data={**common_data, "rule_version": "3.1"},
        files={
            "package_image": ("pkg.png", pkg_bytes, "image/png"),
            "certificate_image": ("cert.png", cert_bytes, "image/png"),
        },
    )
    assert r30.status_code == 200 and r30.json()["label"] == "pass"
    assert r31.status_code == 200 and r31.json()["label"] == "reject"
    assert r31.json()["reason_code"] == "carrier_threshold_violation"

    run30 = r30.json()
    run_id = run30["run_id"]

    # 列表接口返回两条记录
    r_list = client.get("/api/audits")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 2

    # 两次连续人工改判 -> 全部只追加保留，不覆盖原始机器结论
    ov1 = client.post(
        f"/api/audits/{run_id}/override",
        json={"override_label": "ambiguous", "operator": "reviewer_a", "reason": "照片反光需复核"},
    )
    assert ov1.status_code == 201
    assert ov1.json()["original_label"] == "pass"
    assert ov1.json()["rule_version"] == "3.0"
    assert ov1.json()["rules_sha256"] == run30["rules_sha256"]
    assert "不计入机器评测指标" in ov1.json()["metrics_isolation_note"]

    ov2 = client.post(
        f"/api/audits/{run_id}/override",
        json={"override_label": "reject", "operator": "lead_b", "reason": "人工复核确认附签破损"},
    )
    assert ov2.status_code == 201
    assert ov2.json()["original_label"] == "pass"

    detail = client.get(f"/api/audits/{run_id}").json()
    assert detail["label"] == "pass"  # 原始机器结论永不被覆盖
    assert detail["effective_label"] == "reject"
    assert len(detail["overrides"]) == 2
    assert [o["override_label"] for o in detail["overrides"]] == ["ambiguous", "reject"]

    # 空白操作者/理由 -> 422；不存在 run_id -> 404
    assert (
        client.post(
            f"/api/audits/{run_id}/override",
            json={"override_label": "pass", "operator": "   ", "reason": "valid"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/audits/run_does_not_exist/override",
            json={"override_label": "pass", "operator": "alice", "reason": "test"},
        ).status_code
        == 404
    )

    # 只读反事实阈值预览（不影响正式库记录）
    r_prev = client.get("/api/preview/threshold?threshold_mm=80&baseline_threshold_mm=100")
    assert r_prev.status_code == 200
    pv = r_prev.json()
    assert pv["read_only_counterfactual"] is True
    assert pv["delta_band_mm"] == [80.0, 100.0]
    assert run_id in pv["affected_run_ids"]
    assert client.get(f"/api/audits/{run_id}").json()["label"] == "pass"


def test_cleanup_expired_uploads(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    old_file = upload_dir / f"{'a' * 32}.png"
    fresh_file = upload_dir / f"{'b' * 32}.png"
    unrelated_file = upload_dir / "keep_me.txt"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")
    unrelated_file.write_bytes(b"txt")

    now_ts = time.time()
    os.utime(old_file, (now_ts - 8 * 86400, now_ts - 8 * 86400))
    os.utime(fresh_file, (now_ts - 1 * 86400, now_ts - 1 * 86400))
    os.utime(unrelated_file, (now_ts - 30 * 86400, now_ts - 30 * 86400))

    removed = cleanup_expired_uploads(upload_dir, retention_days=7, now_ts=now_ts)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()
    assert unrelated_file.exists()


@pytest.mark.skipif(not (DEV_INPUTS.exists() and DEV_GOLD.exists()), reason="本地 O2 数据包不存在（CI 环境跳过）")
def test_local_o2_end_to_end_audit_api(tmp_path: Path) -> None:
    golds = [json.loads(x) for x in DEV_GOLD.read_text(encoding="utf-8").splitlines() if x.strip()]
    inputs = {
        row["audit_unit_id"]: row
        for row in (json.loads(x) for x in DEV_INPUTS.read_text(encoding="utf-8").splitlines() if x.strip())
    }
    target = next(
        g
        for g in golds
        if g["rule_id"] == "B001"
        and g["rule_version"] == "3.0"
        and g["label"] == "pass"
        and g["applicability"] == "applicable"
        and len(inputs[g["audit_unit_id"]]["materials"]) == 2
    )
    task = inputs[target["audit_unit_id"]]
    base_dir = DEV_INPUTS.parent
    pkg_mat = next(m for m in task["materials"] if m["role"] in ("package_photos", "tag_photos"))
    cert_mat = next(m for m in task["materials"] if m["role"] == "certificate_pages")

    client, _ = _make_client(tmp_path, use_fake_scan=False)
    meta = task["metadata"]
    res = client.post(
        "/api/audit",
        data={
            "rule_id": task["rule_id"],
            "rule_version": str(task["rule_version"]),
            "market": meta["market"],
            "category": meta["category"],
            "power_mode": meta["power_mode"],
            "declared_model": meta["declared_model"],
            "package_longest_edge_mm": str(meta["package_longest_edge_mm"]),
            "review_date": task["review_date"],
        },
        files={
            "package_image": ("pkg.png", (base_dir / pkg_mat["relative_path"]).read_bytes(), "image/png"),
            "certificate_image": ("cert.png", (base_dir / cert_mat["relative_path"]).read_bytes(), "image/png"),
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "pass"
    assert body["applicability"] == "applicable"
    assert body["evidence"]
    assert all(0.0 <= ev["bbox"][0] < ev["bbox"][2] <= 1.0 for ev in body["evidence"])
