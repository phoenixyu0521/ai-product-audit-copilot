"""第 1 步：最小多模态审核脚本（约 65 行，无框架、无网页）。

输入：一张商品包装图片 + 商家申报的型号
输出：OCR 读到的每一行文字和坐标 + 最终审核结论（pass / reject / ambiguous）
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

from rapidocr_onnxruntime import RapidOCR


def normalize_model(text: str) -> str:
    """把型号统一成可比较的标准格式：
    1. NFKC：把全角字符（如 ＥＤＵ－７５３）转成半角（EDU-753）
    2. 去掉空格和连字符（EDU-753 和 edu 753 视为同一型号）
    3. 全部转小写；但绝不把字母 O 当数字 0、也不把字母 I 当数字 1
    """
    s = unicodedata.normalize("NFKC", text).strip()
    s = s.replace(" ", "").replace("-", "")
    return s.lower()


def audit_single_image(image_path: Path, declared_model: str) -> dict:
    # 1. 用 RapidOCR 把图片里的文字和四点坐标读出来（本地 CPU 运行，不花 API 钱）
    ocr = RapidOCR()
    results, _ = ocr(str(image_path))

    print(f"\n[1] OCR 从图片中读到了 {len(results or [])} 行文字：")
    lines: list[str] = []
    for box, text, score in results or []:
        clean = unicodedata.normalize("NFKC", str(text)).strip()
        lines.append(clean)
        # box 是文字四个角在图片上的像素坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        x1, y1 = int(box[0][0]), int(box[0][1])
        x2, y2 = int(box[2][0]), int(box[2][1])
        print(f"    - 文本: {clean:<28} | 置信度: {score:.2f} | 像素框: ({x1},{y1})->({x2},{y2})")

    # 2. 找到包含「型号」的那一行，拆出冒号后面的实际值
    model_line = next((ln for ln in lines if ln.startswith("型号") or ln.startswith("主型号")), None)
    if model_line is None:
        return {"label": "reject", "reason": "图片中没有找到「型号」字段"}

    parts = re.split(r"[:：]", model_line, maxsplit=1)
    found_value = parts[1].strip() if len(parts) == 2 else ""

    # 3. 如果看到了「型号:」但后面是空的（比如被贴纸遮挡了），不能瞎猜，先转人工
    if not found_value:
        return {
            "label": "ambiguous",
            "reason": f"只看到字段名「{model_line}」但读不到型号值（可能被遮挡），转人工复核",
        }

    # 4. 归一化后严格比对
    if normalize_model(found_value) == normalize_model(declared_model):
        return {
            "label": "pass",
            "reason": f"包装型号「{found_value}」与申报型号「{declared_model}」匹配",
        }
    return {
        "label": "reject",
        "reason": f"包装型号「{found_value}」与申报型号「{declared_model}」不一致",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第 1 步：单张商品图最小 OCR 审核脚本")
    parser.add_argument("--image", required=True, help="商品包装图路径")
    parser.add_argument("--model", required=True, help="商家申报的型号，例如 EDU-753")
    args = parser.parse_args()

    verdict = audit_single_image(Path(args.image), args.model)
    print("\n[2] 审核结论：")
    print(f"    结论: {verdict['label']}")
    print(f"    原因: {verdict['reason']}\n")
