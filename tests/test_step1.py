"""Step 1 自动化验收测试：覆盖核心正反用例、多分辨率与越界/无效 bbox、EXIF 旋转归一与本地真图冒烟。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from step1_ocr_audit import (
    OCRLine,
    audit_lines,
    audit_single_image,
    load_image_exif_normalized,
    quad_to_norm_xyxy,
)

CLEAR_IMG = Path("data/o2_public/03_公开开发集/inputs/assets/s4d59c70bac11cb9a3c8ba16672f21287/fc7d50c929879a3e310e7fa5380901852.png")
OCCLUDED_IMG = Path("data/o2_public/03_公开开发集/inputs/assets/s7b06269ac191e8980fff12c99a611c0b/f3fc40cc86eb4f385d17845c80d61341b.png")


def test_quad_to_norm_xyxy_contract() -> None:
    quad = [[144, 108], [432, 108], [432, 216], [144, 216]]
    bbox = quad_to_norm_xyxy(quad, img_w=1440, img_h=1080)
    assert bbox == [0.1, 0.1, 0.3, 0.2]
    assert 0.0 <= bbox[0] < bbox[2] <= 1.0
    assert 0.0 <= bbox[1] < bbox[3] <= 1.0


@pytest.mark.parametrize(
    ("img_w", "img_h", "quad", "expected"),
    [
        # 竖图（720x1280）
        (720, 1280, [[72, 256], [360, 256], [360, 640], [72, 640]], [0.1, 0.2, 0.5, 0.5]),
        # 超宽图（1920x800）
        (1920, 800, [[192, 80], [960, 80], [960, 400], [192, 400]], [0.1, 0.1, 0.5, 0.5]),
        # 方图（500x500）且部分越界 -> 安全裁剪至 [0, 1]
        (500, 500, [[-25, -10], [550, -10], [550, 250], [-25, 250]], [0.0, 0.0, 1.0, 0.5]),
    ],
)
def test_quad_to_norm_xyxy_multi_resolution_and_clamping(
    img_w: int, img_h: int, quad: list[list[float]], expected: list[float]
) -> None:
    assert quad_to_norm_xyxy(quad, img_w=img_w, img_h=img_h) == expected


@pytest.mark.parametrize(
    ("img_w", "img_h", "quad"),
    [
        # 完全在画外（裁剪后 x1 == x2 == 1.0）
        (1000, 1000, [[1100, 100], [1200, 100], [1200, 200], [1100, 200]]),
        # 零宽度退化框
        (1000, 1000, [[200, 100], [200, 100], [200, 300], [200, 300]]),
        # 非法图像尺寸
        (0, 1000, [[10, 10], [50, 10], [50, 50], [10, 50]]),
        # 点集为空
        (1000, 1000, []),
    ],
)
def test_quad_to_norm_xyxy_rejects_invalid_or_degenerate_box(
    img_w: int, img_h: int, quad: list[list[float]]
) -> None:
    with pytest.raises(ValueError):
        quad_to_norm_xyxy(quad, img_w=img_w, img_h=img_h)


def test_load_image_exif_normalized_rotates_orientation_6(tmp_path: Path) -> None:
    """带 EXIF Orientation=6（顺时针 90°）的 400x200 原图读取后应转正为 200x400。"""
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    # 左上角画一块红色标记，顺时针旋转 90° 后应落到右上角
    for x in range(40):
        for y in range(40):
            img.putpixel((x, y), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    p = tmp_path / "rotated.jpg"
    img.save(p, format="JPEG", exif=exif, quality=95)

    norm_img = load_image_exif_normalized(p)
    assert norm_img.size == (200, 400)
    # 旋转后原左上角红色块移至右上角附近，原左下角仍为白色
    r_tr, g_tr, b_tr = norm_img.getpixel((180, 20))
    r_bl, g_bl, b_bl = norm_img.getpixel((20, 380))
    assert r_tr > 200 and g_tr < 50 and b_tr < 50
    assert r_bl > 240 and g_bl > 240 and b_bl > 240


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


@pytest.mark.parametrize(
    ("found_text", "declared_model"),
    [
        ("型号:EDU-7O3", "EDU-703"),  # O vs 0
        ("型号:EDU-I53", "EDU-153"),  # I vs 1
    ],
)
def test_case4_confusable_chars_tiered_by_confidence(found_text: str, declared_model: str) -> None:
    # 清晰印刷（高置信度 >= 0.90）：按规则总则与 R012 不接受 O/0、I/1 替代 -> reject
    clear_line = [OCRLine(text=found_text, bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.98)]
    res_clear = audit_lines(clear_line, declared_model)
    assert res_clear["label"] == "reject"
    assert res_clear["reason_code"] == "confusable_char_clear_mismatch"

    # 模糊/低置信度（< 0.90，可能是 OCR 识错）：转人工 -> ambiguous
    blurry_line = [OCRLine(text=found_text, bbox=[0.17, 0.24, 0.33, 0.28], confidence=0.72)]
    res_blurry = audit_lines(blurry_line, declared_model)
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
