"""Step 1：最小单图 OCR 预审脚本（确立坐标归一化契约 + 型号四级比对顺序）。

核心契约（供后续 Step 2–4 全链路复用）：
1. 坐标契约：OCR 入口即把像素四点框转换为归一化 [x1, y1, x2, y2]（0~1，左上角为原点）
2. 型号四级比对：
   ① 精确匹配 -> pass
   ② 归一化匹配（NFKC + 忽略大小写/空格/连字符，不含 O/0、I/1）-> pass
   ③ 仅差 O/0 或 I/1 的近失配：高置信度清晰印刷 -> reject；低置信度/模糊 -> ambiguous
   ④ 其他不匹配 -> reject
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

CONFUSABLE_CONFIDENCE_THRESHOLD = 0.90


@dataclass(frozen=True)
class OCRLine:
    text: str
    bbox: list[float]  # 统一归一化坐标 [x1, y1, x2, y2]，范围 0~1，左上角原点
    confidence: float


def nfkc_strip(text: str) -> str:
    """Unicode NFKC（全角转半角）并去首尾空白。"""
    return unicodedata.normalize("NFKC", text).strip()


def normalize_model(text: str) -> str:
    """规则总则型号归一化：NFKC + 去半角空格/连字符 + 小写；严禁合并 O/0 或 I/1。"""
    s = nfkc_strip(text).replace(" ", "").replace("-", "")
    return s.lower()


def _collapse_confusables(norm_model: str) -> str:
    """仅用于检测「是否仅仅差在 O/0 或 I/1」的辅助归一化，绝不用于直接放行。"""
    return norm_model.replace("o", "0").replace("i", "1").replace("l", "1")


def quad_to_norm_xyxy(quad: list[list[float]], img_w: int, img_h: int) -> list[float]:
    """把 OCR 输出的像素四点框转换为归一化 [x1, y1, x2, y2]（0~1）。"""
    xs = [pt[0] for pt in quad]
    ys = [pt[1] for pt in quad]
    x1 = max(0.0, min(1.0, min(xs) / img_w))
    y1 = max(0.0, min(1.0, min(ys) / img_h))
    x2 = max(0.0, min(1.0, max(xs) / img_w))
    y2 = max(0.0, min(1.0, max(ys) / img_h))
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def compare_model(found: str, declared: str, ocr_confidence: float = 1.0) -> tuple[str, str, str]:
    """四级型号比对，返回 (label, reason_code, reason)。"""
    f_clean = nfkc_strip(found)
    d_clean = nfkc_strip(declared)

    # ① 精确匹配
    if f_clean == d_clean:
        return "pass", "exact_match", f"包装型号「{f_clean}」与申报型号「{d_clean}」精确一致"

    # ② 规则总则归一化匹配（忽略大小写、空格、连字符，保留 O≠0 / I≠1）
    f_norm = normalize_model(f_clean)
    d_norm = normalize_model(d_clean)
    if f_norm == d_norm:
        return "pass", "normalized_match", f"包装型号「{f_clean}」经归一化后与申报型号「{d_clean}」一致"

    # ③ 仅差 O/0 或 I/1 的相似字符近失配：按 OCR 清晰度分流
    if _collapse_confusables(f_norm) == _collapse_confusables(d_norm):
        if ocr_confidence < CONFUSABLE_CONFIDENCE_THRESHOLD:
            return (
                "ambiguous",
                "confusable_char_low_confidence",
                f"包装「{f_clean}」与申报「{d_clean}」仅差易混字符(O/0或I/1)且 OCR 置信度偏低({ocr_confidence:.2f})，转人工复核",
            )
        return (
            "reject",
            "confusable_char_clear_mismatch",
            f"包装「{f_clean}」清晰印刷且与申报「{d_clean}」存在 O/0 或 I/1 替代，按规则总则与 R012 判驳回",
        )

    # ④ 其他明确不匹配
    return "reject", "model_mismatch", f"包装型号「{f_clean}」与申报型号「{d_clean}」不一致"


def extract_ocr_lines(image_path: Path) -> list[OCRLine]:
    """运行本地 CPU RapidOCR，并在入口统一输出归一化 xyxy 坐标。"""
    from rapidocr_onnxruntime import RapidOCR

    with Image.open(image_path) as img:
        img_w, img_h = img.size

    ocr = RapidOCR()
    results, _ = ocr(str(image_path))
    lines: list[OCRLine] = []
    for quad, text, score in results or []:
        lines.append(
            OCRLine(
                text=nfkc_strip(str(text)),
                bbox=quad_to_norm_xyxy(quad, img_w, img_h),
                confidence=round(float(score), 4),
            )
        )
    return lines


def audit_lines(lines: list[OCRLine], declared_model: str) -> dict[str, Any]:
    """纯函数核心判断（与 OCR 引擎解耦，方便单元测试与 CI 快速回归）。"""
    model_line = next((ln for ln in lines if ln.text.startswith(("型号", "主型号"))), None)
    if model_line is None:
        return {
            "label": "reject",
            "reason_code": "missing_model_field",
            "reason": "图片中未找到「型号」字段",
            "evidence_bbox": None,
        }

    parts = re.split(r"[:：]", model_line.text, maxsplit=1)
    found_value = parts[1].strip() if len(parts) == 2 else ""

    # 文本线索：字段名存在但值为空（可能被遮挡贴纸盖住）-> 严禁脑补，转人工
    if not found_value:
        return {
            "label": "ambiguous",
            "reason_code": "empty_value_possible_occlusion",
            "reason": f"检测到「{model_line.text}」但型号值为空（疑似遮挡不可读），转人工复核",
            "evidence_bbox": model_line.bbox,
        }

    label, reason_code, reason = compare_model(found_value, declared_model, model_line.confidence)
    return {
        "label": label,
        "reason_code": reason_code,
        "reason": reason,
        "evidence_bbox": model_line.bbox,
    }


def audit_single_image(image_path: Path, declared_model: str) -> dict[str, Any]:
    lines = extract_ocr_lines(image_path)
    print(f"\n[1] OCR 识别到 {len(lines)} 行（坐标已统一转为归一化 xyxy 0~1）：")
    for ln in lines:
        print(f"    - {ln.text:<28} | conf={ln.confidence:.2f} | norm_bbox={ln.bbox}")
    return audit_lines(lines, declared_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1：单图 OCR 归一化与四级型号比对脚本")
    parser.add_argument("--image", required=True, help="商品包装图路径")
    parser.add_argument("--model", required=True, help="商家申报型号，如 EDU-753")
    args = parser.parse_args()

    verdict = audit_single_image(Path(args.image), args.model)
    print("\n[2] 预审结论：")
    print(f"    结论: {verdict['label']} ({verdict['reason_code']})")
    print(f"    依据: {verdict['reason']}")
    print(f"    证据归一化框: {verdict['evidence_bbox']}\n")
