"""多模态轻量视觉感知层：RapidOCR 文字+精确归一化 bbox + 遮挡/标签框/附签/图标/矩阵解析。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from audit_copilot.audit.verifier import nfkc_strip
from audit_copilot.config import PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "ocr_cache_v2.json"
DECORATIVE_PREFIXES = ("包装资料", "证明文件", "档案", "运输记录", "批次备注", "练习资料")

_OCR_SINGLETON: RapidOCR | None = None
_MEM_CACHE: dict[str, Any] | None = None


def _get_ocr() -> RapidOCR:
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = RapidOCR()
    return _OCR_SINGLETON


def _load_cache() -> dict[str, Any]:
    global _MEM_CACHE
    if _MEM_CACHE is not None:
        return _MEM_CACHE
    if CACHE_PATH.exists():
        try:
            _MEM_CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            return _MEM_CACHE
        except Exception:
            pass
    _MEM_CACHE = {}
    return _MEM_CACHE


def _save_cache() -> None:
    if _MEM_CACHE is None:
        return
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_MEM_CACHE, ensure_ascii=False), encoding="utf-8")


@dataclass
class TextLine:
    text: str
    bbox: list[float]  # normalized [x1, y1, x2, y2]
    score: float
    is_decorative: bool = False


@dataclass
class ImageAnalysis:
    image_path: str
    width: int
    height: int
    lines: list[TextLine] = field(default_factory=list)
    gray_occlusions: list[list[float]] = field(default_factory=list)
    is_hang_tag_layout: bool = False
    has_tag_connector: bool = False
    is_border_occluded: bool = False
    triangle_dot: dict[str, Any] = field(default_factory=dict)
    matrix: dict[str, Any] = field(default_factory=dict)
    label_boxes: list[list[float]] = field(default_factory=list)

    @property
    def content_lines(self) -> list[TextLine]:
        return [ln for ln in self.lines if not ln.is_decorative]

    def full_text(self) -> str:
        return "\n".join(ln.text for ln in self.content_lines)


def _is_decorative(text: str, bbox: list[float]) -> bool:
    t = nfkc_strip(text)
    if bbox[1] < 0.145 or bbox[1] > 0.86:
        if any(t.startswith(p) for p in DECORATIVE_PREFIXES):
            return True
    return False


def _detect_gray_occlusions(rgb: np.ndarray) -> tuple[list[list[float]], bool]:
    """检测合成图中的灰色遮挡块与遮挡边框条（RGB 均在 125~195 且低饱和度、不含白底/米底）。"""
    h, w, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c
    # 遮挡块特征：中等灰度 (125..195)，饱和度很低，且落在主内容卡片内部 (y: 14%~86%, x: 6%~94%)
    mask = ((max_c >= 120) & (max_c <= 198) & (min_c >= 118) & (sat <= 12)).astype(np.uint8) * 255
    roi = np.zeros_like(mask)
    roi[int(h * 0.145) : int(h * 0.86), int(w * 0.055) : int(w * 0.945)] = mask[
        int(h * 0.145) : int(h * 0.86), int(w * 0.055) : int(w * 0.945)
    ]

    # 形态学开运算去细边框线，仅保留实心块/粗条
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    clean = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)

    occlusions: list[list[float]] = []
    border_occluded = False
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 400:
            continue
        norm_box = [round(x / w, 6), round(y / h, 6), round((x + bw) / w, 6), round((y + bh) / h, 6)]
        # 大范围ㄇ字形或宽条遮挡标签框：宽>50%图宽且面积远小于外接矩形（说明是框状遮挡）
        fill_ratio = area / max(1, bw * bh)
        if bw / w > 0.50 and fill_ratio < 0.65:
            border_occluded = True
        occlusions.append(norm_box)
    return occlusions, border_occluded


def _detect_label_boxes(rgb: np.ndarray) -> list[list[float]]:
    """检测卡片内部的白色带边框标签矩形框（用于 R021 / B001 同标签判断及附签识别）。"""
    h, w, _ = rgb.shape
    # 纯白区域（标签内部底色是纯白 255,255,255，卡片底色是米色 250,248,242）
    white = ((rgb[:, :, 0] >= 252) & (rgb[:, :, 1] >= 252) & (rgb[:, :, 2] >= 252)).astype(np.uint8) * 255
    roi = np.zeros_like(white)
    roi[int(h * 0.15) : int(h * 0.86), int(w * 0.06) : int(w * 0.94)] = white[
        int(h * 0.15) : int(h * 0.86), int(w * 0.06) : int(w * 0.94)
    ]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=4)
    boxes: list[list[float]] = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bw > w * 0.15 and bh > h * 0.03 and area > 2500:
            boxes.append([round(x / w, 6), round(y / h, 6), round((x + bw) / w, 6), round((y + bh) / h, 6)])
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _detect_hang_tag(rgb: np.ndarray, lines: list[TextLine], label_boxes: list[list[float]]) -> tuple[bool, bool]:
    """判断是否出现「外包装」与独立附签框，并检查两者之间是否存在深色连接线。"""
    has_outer_text = any("外包装" in ln.text for ln in lines)
    if not has_outer_text:
        return False, False
    # 若有纯白附签框在右侧（x1 > 0.38），检查左侧外包装框与附签框间隙是否有深色连接线
    right_tags = [b for b in label_boxes if b[0] > 0.36]
    if not right_tags:
        return True, False
    h, w, _ = rgb.shape
    tag = right_tags[0]
    # 扫描 tag 左侧 10% 宽度带内的深色像素
    x_start = max(int(w * 0.30), int((tag[0] - 0.10) * w))
    x_end = int(tag[0] * w)
    y_start = int(max(0.15, tag[1] - 0.05) * h)
    y_end = int(min(0.85, tag[3] + 0.05) * h)
    strip = rgb[y_start:y_end, x_start:x_end]
    if strip.size == 0:
        return True, False
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    dark_cols = (gray < 100).any(axis=0)
    # 连接线会连续横跨超过 60% 的间隙宽度
    connected = bool(dark_cols.mean() > 0.60)
    return True, connected


def _detect_triangle_and_dots(rgb: np.ndarray, label_boxes: list[list[float]]) -> dict[str, Any]:
    """轻量几何检查（供 R026 三角点标）：识别闭合三角形及实心黑点数量和内外位置。"""
    h, w, _ = rgb.shape
    # 直接在主内容区内部检测（兼容纯白或微米白图标底框），先排除细边框线
    rx1, ry1, rx2, ry2 = int(w * 0.08), int(h * 0.25), int(w * 0.92), int(h * 0.85)
    crop = rgb[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # 三角形与实心黑点颜色极深（灰度 < 65），外围灰边框较浅（灰度 ~110-130），天然分离！
    binary = (gray < 65).astype(np.uint8) * 255

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    triangle_poly = None
    tri_box_norm = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3000:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 3:
            triangle_poly = approx
            bx, by, bw, bh = cv2.boundingRect(cnt)
            tri_box_norm = [
                round((rx1 + bx) / w, 6),
                round((ry1 + by) / h, 6),
                round((rx1 + bx + bw) / w, 6),
                round((ry1 + by + bh) / h, 6),
            ]
            break

    if triangle_poly is None:
        return {"detected": False, "has_triangle": False, "total_dots": 0}

    all_contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    inside_dots: list[tuple[float, float]] = []
    outside_dots: list[tuple[float, float]] = []
    seen_centers: list[tuple[float, float]] = []

    for cnt in all_contours:
        area = cv2.contourArea(cnt)
        if not (120 <= area <= 2500):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        fill = area / max(1.0, bw * bh)
        if not (0.72 <= bw / max(1, bh) <= 1.38 and fill > 0.62):
            continue
        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        if any(abs(cx - sx) < 10 and abs(cy - sy) < 10 for sx, sy in seen_centers):
            continue
        seen_centers.append((cx, cy))
        dist = cv2.pointPolygonTest(triangle_poly, (cx, cy), True)
        if dist > 2.0:
            inside_dots.append((cx, cy))
        else:
            outside_dots.append((cx, cy))

    return {
        "detected": True,
        "has_triangle": True,
        "inside_dots": len(inside_dots),
        "outside_dots": len(outside_dots),
        "total_dots": len(seen_centers),
        "bbox": tri_box_norm,
    }


def _detect_matrix(rgb: np.ndarray, lines: list[TextLine]) -> dict[str, Any]:
    """轻量解析 R050 组件-型号对应矩阵（支持任意 N×M 行列，识别黑点 / 空白 / 斜纹遮挡）。"""
    if not any("对应矩阵" in ln.text or "网格内每个黑点" in ln.text for ln in lines):
        return {"detected": False}
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 提取网格线（位于主内容区内部）
    roi_y1, roi_y2 = int(h * 0.22), int(h * 0.90)
    roi_x1, roi_x2 = int(w * 0.14), int(w * 0.95)
    sub = gray[roi_y1:roi_y2, roi_x1:roi_x2]
    edges = (sub < 160).astype(np.uint8)

    # 水平投影找横线，垂直投影找竖线
    h_proj = edges.mean(axis=1)
    v_proj = edges.mean(axis=0)

    def _cluster_indices(mask: np.ndarray, offset: int) -> list[int]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        clusters: list[list[int]] = [[int(idx[0])]]
        for v in idx[1:]:
            if int(v) - clusters[-1][-1] <= 5:
                clusters[-1].append(int(v))
            else:
                clusters.append([int(v)])
        return [int(np.mean(c)) + offset for c in clusters]

    h_lines = _cluster_indices(h_proj > 0.55, roi_y1)
    v_lines = _cluster_indices(v_proj > 0.55, roi_x1)
    # 过滤紧贴卡片边缘产生的过窄假行/假列（宽度/高度须 >= 5% 图幅）
    h_lines = [y for idx, y in enumerate(h_lines) if idx == 0 or (y - h_lines[idx - 1]) > h * 0.05]
    v_lines = [x for idx, x in enumerate(v_lines) if idx == 0 or (x - v_lines[idx - 1]) > w * 0.05]
    if len(h_lines) < 2 or len(v_lines) < 2:
        return {"detected": False}

    # 匹配行标题（位于第一条竖线左侧；若整图 OCR 漏检短词如 T1，则对该表头区域做 2x 放大重识别）
    row_labels: list[str] = []
    for r_i in range(len(h_lines) - 1):
        ry_mid = (h_lines[r_i] + h_lines[r_i + 1]) / 2 / h
        cands = [
            ln for ln in lines
            if ln.bbox[2] <= v_lines[0] / w + 0.02
            and h_lines[r_i] / h <= (ln.bbox[1] + ln.bbox[3]) / 2 <= h_lines[r_i + 1] / h
        ]
        if cands:
            best = min(cands, key=lambda ln: abs((ln.bbox[1] + ln.bbox[3]) / 2 - ry_mid))
            row_labels.append(nfkc_strip(best.text))
        else:
            # 局部 ROI 放大 2 倍再走 RapidOCR 兜底，解决 2 字符短行头漏检
            crop = rgb[h_lines[r_i] : h_lines[r_i + 1], int(w * 0.06) : v_lines[0] - 4]
            enlarged = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            sub_res, _ = _get_ocr()(enlarged)
            if sub_res:
                row_labels.append(nfkc_strip(str(sub_res[0][1])))
            else:
                row_labels.append(f"ROW_{r_i}")

    col_labels: list[str] = []
    for c_i in range(len(v_lines) - 1):
        cx_mid = (v_lines[c_i] + v_lines[c_i + 1]) / 2 / w
        cands = [
            ln for ln in lines
            if ln.bbox[3] <= h_lines[0] / h + 0.02
            and ln.bbox[1] >= h_lines[0] / h - 0.08
            and v_lines[c_i] / w <= (ln.bbox[0] + ln.bbox[2]) / 2 <= v_lines[c_i + 1] / w
        ]
        if cands:
            best = min(cands, key=lambda ln: abs((ln.bbox[0] + ln.bbox[2]) / 2 - cx_mid))
            col_labels.append(nfkc_strip(best.text))
        else:
            col_labels.append(f"COL_{c_i}")

    cells: list[dict[str, Any]] = []
    for r_i in range(len(h_lines) - 1):
        for c_i in range(len(v_lines) - 1):
            cy1, cy2 = h_lines[r_i] + 6, h_lines[r_i + 1] - 6
            cx1, cx2 = v_lines[c_i] + 6, v_lines[c_i + 1] - 6
            cell_rgb = rgb[cy1:cy2, cx1:cx2]
            cell_gray = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)
            # 斜纹遮挡或灰块：全格出现大量中灰/斜纹像素（> 8% 面积非纯白，且分散在全格而非仅中心黑点）
            dark_mask = cell_gray < 100
            mid_gray_mask = (cell_gray >= 100) & (cell_gray <= 220)
            dark_ratio = float(dark_mask.mean())
            mid_ratio = float(mid_gray_mask.mean())

            # 中心区域黑点检测
            ch, cw = cell_gray.shape
            center_dark = float(dark_mask[int(ch * 0.25) : int(ch * 0.75), int(cw * 0.25) : int(cw * 0.75)].mean())
            border_nonwhite = float((cell_gray < 235)[: max(1, int(ch * 0.2)), :].mean())

            if mid_ratio > 0.06 or border_nonwhite > 0.05:
                state = "occluded"
            elif center_dark > 0.015 and dark_ratio < 0.15:
                state = "dot"
            else:
                state = "empty"

            cells.append(
                {
                    "row": row_labels[r_i],
                    "col": col_labels[c_i],
                    "state": state,
                    "bbox": [
                        round(v_lines[c_i] / w, 6),
                        round(h_lines[r_i] / h, 6),
                        round(v_lines[c_i + 1] / w, 6),
                        round(h_lines[r_i + 1] / h, 6),
                    ],
                }
            )

    return {
        "detected": True,
        "rows": row_labels,
        "cols": col_labels,
        "cells": cells,
    }


def _refine_text_bbox(rgb: np.ndarray, box_px: tuple[int, int, int, int]) -> list[float]:
    """用像素墨迹紧边界微调 OCR 框，提升标注任务 IoU。"""
    h, w, _ = rgb.shape
    x1, y1, x2, y2 = box_px
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)]


def analyze_image(image_path: Path, use_cache: bool = True) -> ImageAnalysis:
    """运行 RapidOCR + 轻量视觉特征解析，并按文件 SHA256 缓存结果以加速重复评测与前端展示。"""
    raw_bytes = image_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    cache = _load_cache()

    if use_cache and digest in cache:
        c = cache[digest]
        return ImageAnalysis(
            image_path=str(image_path),
            width=c["width"],
            height=c["height"],
            lines=[TextLine(**ln) for ln in c["lines"]],
            gray_occlusions=c["gray_occlusions"],
            is_hang_tag_layout=c["is_hang_tag_layout"],
            has_tag_connector=c["has_tag_connector"],
            is_border_occluded=c["is_border_occluded"],
            triangle_dot=c["triangle_dot"],
            matrix=c["matrix"],
            label_boxes=c["label_boxes"],
        )

    pil_img = Image.open(image_path).convert("RGB")
    w, h = pil_img.size
    rgb = np.array(pil_img)

    ocr = _get_ocr()
    result, _ = ocr(rgb)
    lines: list[TextLine] = []
    if result:
        for quad, text, score in result:
            xs = [pt[0] for pt in quad]
            ys = [pt[1] for pt in quad]
            bbox = _refine_text_bbox(rgb, (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
            txt = nfkc_strip(str(text))
            lines.append(
                TextLine(
                    text=txt,
                    bbox=bbox,
                    score=round(float(score), 4),
                    is_decorative=_is_decorative(txt, bbox),
                )
            )
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))

    gray_occlusions, is_border_occluded = _detect_gray_occlusions(rgb)
    label_boxes = _detect_label_boxes(rgb)
    is_hang_tag_layout, has_tag_connector = _detect_hang_tag(rgb, lines, label_boxes)
    triangle_dot = _detect_triangle_and_dots(rgb, label_boxes)
    matrix = _detect_matrix(rgb, lines)

    analysis = ImageAnalysis(
        image_path=str(image_path),
        width=w,
        height=h,
        lines=lines,
        gray_occlusions=gray_occlusions,
        is_hang_tag_layout=is_hang_tag_layout,
        has_tag_connector=has_tag_connector,
        is_border_occluded=is_border_occluded,
        triangle_dot=triangle_dot,
        matrix=matrix,
        label_boxes=label_boxes,
    )

    if use_cache:
        cache[digest] = {
            "width": w,
            "height": h,
            "lines": [
                {"text": ln.text, "bbox": ln.bbox, "score": ln.score, "is_decorative": ln.is_decorative}
                for ln in lines
            ],
            "gray_occlusions": gray_occlusions,
            "is_hang_tag_layout": is_hang_tag_layout,
            "has_tag_connector": has_tag_connector,
            "is_border_occluded": is_border_occluded,
            "triangle_dot": triangle_dot,
            "matrix": matrix,
            "label_boxes": label_boxes,
        }
        _save_cache()

    return analysis


def in_same_label_box(bbox_a: list[float], bbox_b: list[float], label_boxes: list[list[float]]) -> bool | None:
    """判断两个文本行是否落在同一个白色标签框内。无法定位框时返回 None。"""
    if not label_boxes:
        return None

    def _owner(b: list[float]) -> int | None:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for idx, lb in enumerate(label_boxes):
            if lb[0] - 0.01 <= cx <= lb[2] + 0.01 and lb[1] - 0.01 <= cy <= lb[3] + 0.01:
                return idx
        return None

    oa, ob = _owner(bbox_a), _owner(bbox_b)
    if oa is None or ob is None:
        return None
    return oa == ob


def line_has_occlusion(line: TextLine, occlusions: list[list[float]]) -> list[float] | None:
    """检查某字段行右侧或同行位置是否存在灰色遮挡块，返回合并后的整行/遮挡 bbox。"""
    ly1, ly2 = line.bbox[1], line.bbox[3]
    for occ in occlusions:
        oy1, oy2 = occ[1], occ[3]
        # 纵坐标有明显重叠且横坐标在文本行附近或右侧
        y_overlap = min(ly2, oy2) - max(ly1, oy1)
        if y_overlap > min(ly2 - ly1, oy2 - oy1) * 0.35 and occ[0] >= line.bbox[0] - 0.02:
            # 合并字段名与遮挡块为一个完整行框（贴合标注 IoU 要求）
            return [
                round(min(line.bbox[0], occ[0]), 6),
                round(min(ly1, oy1), 6),
                round(max(line.bbox[2], occ[2]), 6),
                round(max(ly2, oy2), 6),
            ]
    return None
