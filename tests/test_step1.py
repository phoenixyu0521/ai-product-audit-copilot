"""Step 1 自动化验收测试：覆盖 4 类核心正反用例 + 归一化 bbox 契约 + 本地真图冒烟。"""

from __future__ import annotations

from pathlib import Path

import pytest

from step1_ocr_audit import OCRLine, audit_lines, audit_single_image, quad_to_norm_xyxy

CLEAR_IMG = Path("data/o2_public/03_公开开发集/inputs/assets/s4d59c70bac11cb9a3c8ba16672f21287/fc7d50c929879a3e310e7fa5380901852.png")
OCCLUDED_IMG = Path("data/o2_public/03_公开开发集/inputs/assets/s7b06269ac191e8980fff12c99a611c0b/f3fc40cc86eb4f385d17845c80d61341b.png")


def test_quad_to_norm_xyxy_contract() -> None:
    quad = [[144, 108], [432, 108], [432, 216], [144, 216]]
    bbox = quad_to_norm_xyxy(quad, img_w=1440, img_h=1080)
    assert bbox == [0.1, 0.1, 0.3, 0.2]
    assert 0.0 <= bbox[0] < bbox[2] <= 1.0
    assert 0.0 <= bbox[1] < bbox[3] <= 1.0


def test_case1_exact_match_pass() -> None:
    lines = [OCRLine(text="型号:EDU-753", bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.99)]
    res = audit_lines(lines, "EDU-753")
    assert res["label"] == "pass"
    assert res["reason_code"] == "exact_match"


def test_case2_normalized_match_pass() -> None:
    lines = [OCRLine(text="型号：ＥＤＵ－７５３", bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.99)]
    res = audit_lines(lines, "edu 753")
    assert res["label"] == "pass"
    assert res["reason_code"] == "normalized_match"


def test_case3_wrong_model_reject() -> None:
    lines = [OCRLine(text="型号:EDU-753", bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.99)]
    res = audit_lines(lines, "EDU-999")
    assert res["label"] == "reject"
    assert res["reason_code"] == "model_mismatch"


def test_case4_confusable_o_zero_tiered_by_confidence() -> None:
    # 清晰印刷（高置信度）：按规则总则与 R012 不接受 O 替代 0 -> reject
    clear_line = [OCRLine(text="型号:EDU-7O3", bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.98)]
    res_clear = audit_lines(clear_line, "EDU-703")
    assert res_clear["label"] == "reject"
    assert res_clear["reason_code"] == "confusable_char_clear_mismatch"

    # 模糊/低置信度（可能是 OCR 识错）：转人工 -> ambiguous
    blurry_line = [OCRLine(text="型号:EDU-7O3", bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.72)]
    res_blurry = audit_lines(blurry_line, "EDU-703")
    assert res_blurry["label"] == "ambiguous"
    assert res_blurry["reason_code"] == "confusable_char_low_confidence"


def test_case5_occluded_empty_value_ambiguous() -> None:
    lines = [OCRLine(text="型号:", bbox=[0.11, 0.18, 0.18, 0.22], confidence=0.99)]
    res = audit_lines(lines, "EDU-753")
    assert res["label"] == "ambiguous"
    assert res["reason_code"] == "empty_value_possible_occlusion"


@pytest.mark.skipif(not CLEAR_IMG.exists(), reason="本地 O2 数据包不存在（CI 环境跳过原图读取）")
def test_local_o2_images_smoke() -> None:
    r_ok = audit_single_image(CLEAR_IMG, "EDU-753")
    assert r_ok["label"] == "pass"
    assert r_ok["evidence_bbox"] is not None
    assert all(0.0 <= v <= 1.0 for v in r_ok["evidence_bbox"])

    r_bad = audit_single_image(CLEAR_IMG, "EDU-999")
    assert r_bad["label"] == "reject"

    r_occ = audit_single_image(OCCLUDED_IMG, "EDU-753")
    assert r_occ["label"] == "ambiguous"
