"""Step 4b 自动化验收测试：静态工作台页面、离线零 CDN 约束、示例加载 API 与端到端联调。"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from audit_engine import MaterialScan
from server import create_app
from step1_ocr_audit import OCRLine


def _fake_scan_factory(is_hang_tag: bool):
    def _scan(path: Path, material_id: str, role: str, page_index: int) -> MaterialScan:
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
                is_hang_tag_layout=is_hang_tag,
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

    return _scan


def test_index_and_static_assets_offline_safe(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "t.db",
        upload_dir=tmp_path / "uploads",
        scan_fn=_fake_scan_factory(False),
        o2_dev_dir=tmp_path / "missing_o2",
    )
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "text/html" in r_idx.headers["content-type"]
    html = r_idx.text
    for expected in (
        "包装标签一致性预审助手",
        "开始审核",
        "人工改判",
        "关联证明页",
        "只读反事实预览",
        "aria-expanded=\"false\"",
    ):
        assert expected in html
    assert "cdn.tailwindcss.com" not in html
    assert "fonts.googleapis.com" not in html

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200 and len(r_css.text) > 500
    assert "--primary: #00288e" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200 and len(r_js.text) > 500
    assert "/api/demo-samples" in r_js.text


def test_demo_samples_synthetic_fallback_and_404_guards(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "t.db",
        upload_dir=tmp_path / "uploads",
        scan_fn=_fake_scan_factory(True),
        o2_dev_dir=tmp_path / "no_o2_here",
    )
    client = TestClient(app)

    r = client.get("/api/demo-samples")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "synthetic_fallback"
    ids = {p["preset_id"] for p in body["presets"]}
    assert ids == {"pass_standard", "hangtag_90mm_v30_pass"}

    for p in body["presets"]:
        for key in ("package_image_url", "certificate_image_url"):
            img_res = client.get(p[key])
            assert img_res.status_code == 200
            assert img_res.headers["content-type"] == "image/png"
            with Image.open(io.BytesIO(img_res.content)) as im:
                assert im.format == "PNG" and im.size[0] > 0 and im.size[1] > 0

    assert client.get("/api/demo-samples/unknown_id/image/package").status_code == 404
    assert client.get("/api/demo-samples/pass_standard/image/invalid_role").status_code == 404


def test_demo_preset_end_to_end_and_threshold_preview(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "t.db",
        upload_dir=tmp_path / "uploads",
        scan_fn=_fake_scan_factory(True),
        o2_dev_dir=tmp_path / "no_o2_here",
    )
    client = TestClient(app)

    presets = client.get("/api/demo-samples").json()["presets"]
    p90 = next(p for p in presets if p["preset_id"] == "hangtag_90mm_v30_pass")
    pkg_png = client.get(p90["package_image_url"]).content
    cert_png = client.get(p90["certificate_image_url"]).content

    res = client.post(
        "/api/audit",
        data={k: str(v) for k, v in p90["form"].items()},
        files={
            "package_image": ("pkg.png", pkg_png, "image/png"),
            "certificate_image": ("cert.png", cert_png, "image/png"),
        },
    )
    assert res.status_code == 200
    run = res.json()
    assert run["label"] == "pass"
    assert run["is_hang_tag"] is True
    assert all(0.0 <= ev["bbox"][0] < ev["bbox"][2] <= 1.0 for ev in run["evidence"])

    pv = client.get("/api/preview/threshold?threshold_mm=80&baseline_threshold_mm=100").json()
    assert pv["read_only_counterfactual"] is True
    assert run["run_id"] in pv["affected_run_ids"]


def test_fallback_demo_real_ocr_end_to_end(tmp_path: Path) -> None:
    """无 O2 数据集且无 Mock OCR 时，兜底示例必须跑通 pass_standard=pass / 90mm@3.0=pass / 90mm@3.1=reject。"""
    app = create_app(
        db_path=tmp_path / "t.db",
        upload_dir=tmp_path / "uploads",
        scan_fn=None,
        o2_dev_dir=tmp_path / "no_o2_here",
    )
    client = TestClient(app)
    ds = client.get("/api/demo-samples").json()
    assert ds["source"] == "synthetic_fallback"
    presets = {p["preset_id"]: p for p in ds["presets"]}

    def _run(preset_id: str, rule_version: str) -> dict:
        preset = presets[preset_id]
        pkg_png = client.get(preset["package_image_url"]).content
        cert_png = client.get(preset["certificate_image_url"]).content
        form = {**{k: str(v) for k, v in preset["form"].items()}, "rule_version": rule_version}
        res = client.post(
            "/api/audit",
            data=form,
            files={
                "package_image": ("pkg.png", pkg_png, "image/png"),
                "certificate_image": ("cert.png", cert_png, "image/png"),
            },
        )
        assert res.status_code == 200
        return res.json()

    r_pass = _run("pass_standard", "3.0")
    assert r_pass["label"] == "pass"
    assert r_pass["is_hang_tag"] is False

    r_90_v30 = _run("hangtag_90mm_v30_pass", "3.0")
    assert r_90_v30["label"] == "pass"
    assert r_90_v30["is_hang_tag"] is True
    assert r_90_v30["has_tag_connector"] is True

    r_90_v31 = _run("hangtag_90mm_v30_pass", "3.1")
    assert r_90_v31["label"] == "reject"
    assert r_90_v31["reason_code"] == "carrier_threshold_violation"


@pytest.mark.skipif(
    not Path("data/o2_public/03_公开开发集/inputs/audit_inputs.jsonl").exists(),
    reason="本地 O2 数据包不存在（CI 环境跳过）",
)
def test_demo_samples_uses_local_o2_when_present(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "t.db",
        upload_dir=tmp_path / "uploads",
        scan_fn=_fake_scan_factory(False),
    )
    client = TestClient(app)
    r = client.get("/api/demo-samples")
    assert r.status_code == 200
    assert r.json()["source"] == "local_o2_public"
    img_res = client.get("/api/demo-samples/pass_standard/image/package")
    assert img_res.status_code == 200
    with Image.open(io.BytesIO(img_res.content)) as im:
        assert im.format == "PNG"
