"""Step 3：10 条公开进阶规则（R005–R060）判定器、视觉几何/矩阵检测与零费用离线朴素基线。

开发纪律声明：
- 所有逻辑仅依据 `01_规则包/进阶规则60条.jsonl` 官方规则原文及冻结 `dev` 集（44 条）开发与调试；
- 严禁参考 `protection` 集（20 条）调整阈值或分支逻辑。
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import cv2
import numpy as np

from step1_ocr_audit import OCRLine, compare_model, get_ocr_engine, nfkc_strip, normalize_model

BATCH_RE = re.compile(r"^(\d{8})-(\d{3})$")
WEIGHT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(kg|g)\b", re.IGNORECASE)
PAIR_ARROW_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*(?:->|→|=>|:|：)\s*(.+?)\s*$")


def parse_compact_date(yyyymmdd: str) -> dt.date | None:
    if not re.match(r"^\d{8}$", yyyymmdd):
        return None
    try:
        return dt.date(int(yyyymmdd[:4]), int(yyyymmdd[4:6]), int(yyyymmdd[6:8]))
    except ValueError:
        return None


def parse_weight_grams(text: str) -> Decimal | None:
    m = WEIGHT_RE.search(nfkc_strip(text))
    if not m:
        return None
    try:
        val = Decimal(m.group(1))
    except InvalidOperation:
        return None
    unit = m.group(2).lower()
    return val * Decimal("1000") if unit == "kg" else val


def detect_triangle_dot(rgb: np.ndarray) -> dict[str, Any]:
    """检测 R026 三角点标志：闭合三角形外轮廓 + 实心点位置（三角内/三角外数量）。"""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y0, y1, x0, x1 = int(h * 0.15), int(h * 0.86), int(w * 0.06), int(w * 0.94)
    roi = np.zeros_like(gray)
    roi[y0:y1, x0:x1] = (gray[y0:y1, x0:x1] < 100).astype(np.uint8) * 255

    contours, _ = cv2.findContours(roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    triangles: list[tuple[float, np.ndarray]] = []
    dot_candidates: list[tuple[float, float, float, tuple[int, int, int, int]]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 40:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 3 and area >= 5000:
            triangles.append((area, approx))
        elif 80 <= area <= 4500:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            ratio = bw / bh if bh > 0 else 99.0
            fill = area / (bw * bh) if (bw * bh) > 0 else 0.0
            if 0.65 <= ratio <= 1.55 and fill >= 0.55:
                m = cv2.moments(cnt)
                if m["m00"] > 0:
                    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
                    dot_candidates.append((cx, cy, area, (bx, by, bw, bh)))

    if not triangles:
        return {"has_triangle": False, "dots_inside": 0, "dots_outside": len(dot_candidates), "bbox": None}

    # 取最大外轮廓作为闭合三角形边框
    triangles.sort(key=lambda x: x[0], reverse=True)
    tri_poly = triangles[0][1]
    tx, ty, tw, th = cv2.boundingRect(tri_poly)
    tri_bbox = [round(tx / w, 6), round(ty / h, 6), round((tx + tw) / w, 6), round((ty + th) / h, 6)]

    # 对相近中心去重（避免内外轮廓重复计点）
    unique_dots: list[tuple[float, float]] = []
    for cx, cy, _area, _rect in dot_candidates:
        if all((cx - ux) ** 2 + (cy - uy) ** 2 > 100 for ux, uy in unique_dots):
            unique_dots.append((cx, cy))

    inside = 0
    outside = 0
    for cx, cy in unique_dots:
        dist = cv2.pointPolygonTest(tri_poly, (cx, cy), False)
        if dist > 0:
            inside += 1
        else:
            outside += 1

    return {
        "has_triangle": True,
        "dots_inside": inside,
        "dots_outside": outside,
        "bbox": tri_bbox,
    }


def _cluster_coords(indices: np.ndarray, gap: int = 6) -> list[int]:
    if len(indices) == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for val in indices[1:]:
        v = int(val)
        if v - groups[-1][-1] <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(round(float(np.mean(g)))) for g in groups]


def _ocr_crop_token(rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> str:
    """对漏读的短行头/列头单元格放大 2x 做局部 OCR，严禁按元数据顺序猜测。"""
    h, w, _ = rgb.shape
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return ""
    crop = rgb[cy1:cy2, cx1:cx2]
    up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    ocr = get_ocr_engine()
    res, _ = ocr(up)
    if not res:
        return ""
    texts = [nfkc_strip(str(t)) for _, t, _ in res if nfkc_strip(str(t))]
    return texts[0] if texts else ""


def detect_component_matrix(rgb: np.ndarray, lines: list[OCRLine]) -> dict[str, Any]:
    """检测 R050 视觉矩阵：定位网格线、还原行列标签（缺读时放大裁剪局部 OCR）、判断每格 dot/empty/unreadable。"""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray < 140).astype(np.uint8) * 255

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 18), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 14)))
    hl = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk)

    ys_raw = _cluster_coords(np.where(hl.sum(axis=1) > w * 255 * 0.15)[0])
    xs_raw = _cluster_coords(np.where(vl.sum(axis=0) > h * 255 * 0.15)[0])

    # 过滤紧贴卡片最外围边框的装饰框线，并剔除相邻间距过窄（<40px）的伪边界线
    def _prune_lines(coords: list[int], low_bound: int, high_bound: int, min_cell: int = 40) -> list[int]:
        inner = [c for c in coords if low_bound <= c <= high_bound]
        if len(inner) < 2:
            return inner
        # 若首尾线与相邻线间距过小（卡片双层边框），删去最外侧边框线
        while len(inner) >= 2 and (inner[1] - inner[0]) < min_cell:
            inner.pop(0)
        while len(inner) >= 2 and (inner[-1] - inner[-2]) < min_cell:
            inner.pop()
        return inner

    ys = _prune_lines(ys_raw, int(h * 0.15), int(h * 0.92))
    xs = _prune_lines(xs_raw, int(w * 0.12), int(w * 0.96))

    if len(ys) < 3 or len(xs) < 3:
        return {"detected": False, "row_labels": [], "col_labels": [], "cells": []}

    n_rows = len(ys) - 1
    n_cols = len(xs) - 1

    # 匹配列头（表格第一条横线上方）
    col_labels: list[str] = []
    header_y1 = max(int(h * 0.14), ys[0] - 90)
    header_y2 = ys[0] - 4
    for c in range(n_cols):
        cx1, cx2 = xs[c], xs[c + 1]
        best = ""
        for ln in lines:
            lx = (ln.bbox[0] + ln.bbox[2]) * 0.5 * w
            ly = (ln.bbox[1] + ln.bbox[3]) * 0.5 * h
            if cx1 <= lx <= cx2 and header_y1 <= ly <= ys[0]:
                if len(ln.text) <= 20 and "黑点" not in ln.text and "空白" not in ln.text:
                    best = ln.text
                    break
        if not best:
            best = _ocr_crop_token(rgb, cx1 + 8, header_y1, cx2 - 8, header_y2)
        col_labels.append(nfkc_strip(best))

    # 匹配行头（表格第一条竖线左侧）
    row_labels: list[str] = []
    label_x1 = max(int(w * 0.055), xs[0] - 180)
    label_x2 = xs[0] - 4
    for r in range(n_rows):
        ry1, ry2 = ys[r], ys[r + 1]
        best = ""
        for ln in lines:
            lx = (ln.bbox[0] + ln.bbox[2]) * 0.5 * w
            ly = (ln.bbox[1] + ln.bbox[3]) * 0.5 * h
            if label_x1 <= lx <= xs[0] and ry1 <= ly <= ry2:
                if len(ln.text) <= 20:
                    best = ln.text
                    break
        if not best:
            best = _ocr_crop_token(rgb, label_x1, ry1 + 10, label_x2, ry2 - 10)
        row_labels.append(nfkc_strip(best))

    # 判定每个单元格状态：unreadable（中灰斜纹覆盖） / dot（实心黑点） / empty（空白）
    cells: list[dict[str, Any]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            x1, x2 = xs[c], xs[c + 1]
            y1, y2 = ys[r], ys[r + 1]
            pad_x = max(8, int((x2 - x1) * 0.08))
            pad_y = max(8, int((y2 - y1) * 0.08))
            cell_rgb = rgb[y1 + pad_y : y2 - pad_y, x1 + pad_x : x2 - pad_x]
            if cell_rgb.size == 0:
                status = "unreadable"
            else:
                cell_gray = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)
                mid_gray_ratio = float(((cell_gray >= 115) & (cell_gray <= 215)).mean())
                dark_ratio = float((cell_gray < 80).mean())
                if mid_gray_ratio > 0.12:
                    status = "unreadable"
                elif dark_ratio > 0.004:
                    status = "dot"
                else:
                    status = "empty"

            cells.append(
                {
                    "row_index": r,
                    "col_index": c,
                    "row_label": row_labels[r],
                    "col_label": col_labels[c],
                    "status": status,
                    "bbox": [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)],
                }
            )

    return {
        "detected": True,
        "row_labels": row_labels,
        "col_labels": col_labels,
        "cells": cells,
    }


def _pack(
    task: dict[str, Any],
    label: str,
    reason_code: str,
    reason: str,
    applicability: str = "applicable",
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "rule_id": task["rule_id"],
        "rule_version": str(task["rule_version"]),
        "label": label,
        "applicability": applicability,
        "reason_code": reason_code,
        "reason": reason,
        "evidence": evidence or [],
        "trace_steps": [{"step": task["rule_id"], "result": label, "detail": reason}],
    }


def audit_advanced_rule(
    task: dict[str, Any],
    scans: list[Any],
    parse_fields_fn: Any,
    parse_iso_date_fn: Any,
) -> dict[str, Any]:
    """分派执行 R005/R010/R014/R021/R026/R035/R041/R048/R050/R060。"""
    rid = task["rule_id"]
    meta = task.get("metadata") or {}
    parsed = [(s, parse_fields_fn(s)) for s in scans]

    # --- R005: 遮挡信息补证 ---
    if rid == "R005":
        target_field = nfkc_strip(str(meta.get("target_field") or "型号"))
        primary_views = []
        supp_views = []
        for s, f in parsed:
            t_items = f.get(target_field) or []
            c_items = f.get("材料编号") or []
            t_item = t_items[0] if t_items else None
            c_item = c_items[0] if c_items else None
            if t_item and not t_item["occluded"] and t_item["value"]:
                supp_views.append((s, t_item, c_item))
            else:
                primary_views.append((s, t_item, c_item))

        if not primary_views:
            return _pack(task, "pass", "no_occlusion_needed", f"目标字段「{target_field}」在主视图清晰可读，无需补图")

        if not supp_views:
            return _pack(task, "reject", "occluded_without_supplement", f"目标字段「{target_field}」被遮挡且未提供清晰补充视图")

        # 校验主图与补图关联键（材料编号）
        p_scan, _, p_code = primary_views[0]
        s_scan, _, s_code = supp_views[0]
        if p_code is None or s_code is None or p_code["occluded"] or s_code["occluded"] or not p_code["value"] or not s_code["value"]:
            return _pack(task, "ambiguous", "supplement_link_key_unclear", "主图或补图关联材料编号不可读，无法确认补图指向同一商品")
        if p_code["value"] != s_code["value"]:
            return _pack(
                task,
                "reject",
                "supplement_code_mismatch",
                f"主图编号「{p_code['value']}」与补图编号「{s_code['value']}」不一致，不能用于补证",
            )
        return _pack(task, "pass", "supplement_verified", f"补图同编号「{s_code['value']}」且清晰补证「{target_field}」")

    # --- R010: 主型号与兼容型号分离 ---
    if rid == "R010":
        declared = str(meta.get("declared_model") or "")
        s0, f0 = parsed[0]
        main_items = f0.get("主型号") or []
        compat_items = f0.get("兼容型号") or []
        if not main_items:
            return _pack(task, "reject", "missing_main_model", "包装缺少「主型号」字段")
        m0 = main_items[0]
        if m0["occluded"] or not m0["value"]:
            return _pack(task, "ambiguous", "occluded_main_model", "包装「主型号」不可读，严禁用兼容型号替代")
        lbl, rcode, rmsg = compare_model(m0["value"], declared, m0["confidence"])
        if lbl == "pass":
            return _pack(task, "pass", rcode, rmsg)
        if lbl == "ambiguous":
            return _pack(task, "ambiguous", rcode, rmsg)
        if compat_items and any(
            normalize_model(x) == normalize_model(declared)
            for x in re.split(r"[,，、;/；\s]+", compat_items[0]["value"])
            if x.strip()
        ):
            return _pack(task, "reject", "only_in_compat_model", f"申报型号「{declared}」仅出现在兼容型号中，与主型号「{m0['value']}」不符")
        return _pack(task, "reject", rcode, rmsg)

    # --- R014: 批次日期与流水号格式 ---
    if rid == "R014":
        s0, f0 = parsed[0]
        b_items = f0.get("批次号") or []
        if not b_items:
            if s0.occlusion_boxes:
                return _pack(task, "ambiguous", "occluded_batch_no", "批次号区域存在遮挡不可读")
            return _pack(task, "reject", "missing_batch_no", "包装缺少「批次号」字段")
        b0 = b_items[0]
        if b0["occluded"] or not b0["value"]:
            return _pack(task, "ambiguous", "occluded_batch_no", "「批次号」被遮挡不可读")
        m = BATCH_RE.match(b0["value"])
        if not m:
            return _pack(task, "reject", "invalid_batch_format", f"批次号「{b0['value']}」不符合 YYYYMMDD-NNN 格式")
        d = parse_compact_date(m.group(1))
        if d is None:
            return _pack(task, "reject", "invalid_batch_calendar_date", f"批次号日期「{m.group(1)}」不是合法公历日期")
        return _pack(task, "pass", "valid_batch_no", f"批次号「{b0['value']}」日期({d})与 3 位流水号格式均合规")

    # --- R021: 型号与编号位于同一标签 ---
    if rid == "R021":
        s0, f0 = parsed[0]
        # 容忍轻度 OCR 错字（如「型亏」），仅当「型号」缺失且同位置出现以「型」开头的键值行
        m_items = f0.get("型号") or f0.get("主型号") or [
            it for k, lst in f0.items() if k.startswith("型") and len(k) == 2 for it in lst
        ]
        c_items = f0.get("材料编号") or []
        if not m_items or not c_items:
            if s0.occlusion_boxes:
                return _pack(task, "ambiguous", "occluded_label_field", "标签区域存在遮挡导致字段不可读")
            return _pack(task, "reject", "missing_required_label_field", "缺少「型号」或「材料编号」字段")
        if s0.occlusion_boxes:
            return _pack(task, "ambiguous", "label_boundary_occluded", "标签边界存在灰色遮挡块，无法确认是否位于同一标签")
        bm, bc = m_items[0]["box_idx"], c_items[0]["box_idx"]
        if bm is None or bc is None:
            return _pack(task, "ambiguous", "label_boundary_unknown", "无法清晰辨认两字段所属标签边界")
        if bm != bc:
            return _pack(task, "reject", "split_across_labels", "「型号」与「材料编号」分散在两张独立标签中")
        return _pack(task, "pass", "same_label_verified", "「型号」与「材料编号」位于同一清晰边界标签内")

    # --- R026: 三角点标志结构 ---
    if rid == "R026":
        s0 = scans[0]
        if s0.occlusion_boxes:
            return _pack(task, "ambiguous", "occluded_triangle_mark", "三角点标志区域被遮挡不可读")
        td = s0.triangle_dot or {}
        has_tri = bool(td.get("has_triangle"))
        in_dots = int(td.get("dots_inside", 0))
        out_dots = int(td.get("dots_outside", 0))
        if has_tri and in_dots == 1 and out_dots == 0:
            return _pack(task, "pass", "triangle_single_dot_ok", "检测到闭合三角形边框且框内恰好 1 个实心点")
        return _pack(
            task,
            "reject",
            "invalid_triangle_dot_structure",
            f"三角点标结构不符：has_triangle={has_tri}, dots_inside={in_dots}, dots_outside={out_dots}",
        )

    # --- R035: 语言声明与关键句一致 ---
    if rid == "R035":
        lang = nfkc_strip(str(meta.get("language_mode") or ""))
        if lang not in ("中文", "英文", "双语"):
            return _pack(task, "ambiguous", "unknown_language_mode", f"申报 language_mode=「{lang}」未知", applicability="unknown")
        s0 = scans[0]
        all_texts = [ln.text for ln in s0.lines]
        joined = "\n".join(all_texts)
        has_zh = "保持干燥" in joined
        # 英文大小写按原文精确比较："Keep dry"
        has_en_exact = "Keep dry" in joined
        need_zh = lang in ("中文", "双语")
        need_en = lang in ("英文", "双语")
        missing = []
        if need_zh and not has_zh:
            missing.append("保持干燥")
        if need_en and not has_en_exact:
            missing.append("Keep dry（区分大小写）")
        if missing:
            if s0.occlusion_boxes and not any("keep dry" in t.lower() for t in all_texts):
                return _pack(task, "ambiguous", "occluded_key_phrase", "关键语区域被遮挡不可读")
            return _pack(task, "reject", "missing_or_wrong_case_phrase", f"language_mode={lang} 缺少精确关键句：{', '.join(missing)}")
        return _pack(task, "pass", "language_phrase_matched", f"language_mode={lang} 所需关键句全部精确匹配")

    # --- R041: 双面数值容差 ---
    if rid == "R041":
        mat_ctx = meta.get("material_context") or {}
        face_weights: dict[str, Decimal | None] = {}
        face_occluded: dict[str, bool] = {}
        for s, f in parsed:
            face = str((mat_ctx.get(s.material_id) or {}).get("face_id") or s.material_id)
            w_items = f.get("标称重量") or []
            if not w_items:
                face_weights[face] = None
                face_occluded[face] = bool(s.occlusion_boxes)
                continue
            w0 = w_items[0]
            if w0["occluded"] or not w0["value"]:
                face_weights[face] = None
                face_occluded[face] = True
            else:
                face_weights[face] = parse_weight_grams(w0["value"])
                face_occluded[face] = False

        if "front" not in face_weights or "back" not in face_weights:
            return _pack(task, "ambiguous", "missing_face_photo", "缺少正面或背面视图，无法完成双面重量比对")
        wf, wb = face_weights["front"], face_weights["back"]
        if wf is None or wb is None:
            if face_occluded.get("front") or face_occluded.get("back"):
                return _pack(task, "ambiguous", "occluded_face_weight", "正面或背面标称重量被遮挡不可读")
            return _pack(task, "reject", "missing_or_invalid_weight", "正面或背面缺少合法标称重量数值")
        if wf <= 0 or wb <= 0:
            return _pack(task, "reject", "non_positive_weight", f"标称重量须大于 0（front={wf}g, back={wb}g）")
        diff = abs(wf - wb)
        max_w = max(wf, wb)
        if diff <= max_w * Decimal("0.01"):
            return _pack(task, "pass", "weight_within_1pct", f"双面重量差 {diff}g <= 1% 容差上限({max_w * Decimal('0.01')}g)")
        return _pack(task, "reject", "weight_diff_exceeds_1pct", f"双面重量差 {diff}g 超过较大值({max_w}g)的 1%")

    # --- R048: 撤回日期边界 ---
    if rid == "R048":
        s0, f0 = parsed[0]
        d_rev = parse_iso_date_fn(str(task.get("review_date") or ""))
        d_wd = parse_iso_date_fn(str(meta.get("withdrawal_date") or ""))
        issue_it = (f0.get("签发日") or f0.get("签发日期") or [None])[0]
        start_it = (f0.get("有效起始日") or [None])[0]
        end_it = (f0.get("有效截止日") or [None])[0]

        if not all([issue_it, start_it, end_it]):
            return _pack(task, "reject", "missing_cert_date_fields", "证明文件缺少签发日或有效起止日")
        if any(x["occluded"] for x in (issue_it, start_it, end_it)):
            return _pack(task, "ambiguous", "occluded_cert_dates", "证明文件日期被遮挡不可读")

        d_issue = parse_iso_date_fn(issue_it["value"])
        d_start = parse_iso_date_fn(start_it["value"])
        d_end = parse_iso_date_fn(end_it["value"])
        if any(d is None for d in (d_issue, d_start, d_end)):
            return _pack(task, "reject", "invalid_calendar_date", "证明文件包含非法公历日期")
        if d_rev is None:
            return _pack(task, "ambiguous", "missing_review_date", "任务缺少合法审核基准日")

        if d_wd is not None:
            if d_wd < d_issue:
                return _pack(task, "ambiguous", "withdrawal_before_issue", f"撤回日({d_wd})早于签发日({d_issue})，记录矛盾转人工")
            if d_rev >= d_wd:
                return _pack(task, "reject", "on_or_after_withdrawal", f"审核基准日({d_rev})在撤回日({d_wd})当天或之后")
        if d_start > d_end or not (d_start <= d_rev <= d_end):
            return _pack(task, "reject", "outside_validity_interval", f"审核基准日({d_rev})不在有效期 [{d_start}, {d_end}] 内")
        return _pack(task, "pass", "valid_before_withdrawal", f"审核日({d_rev})早于撤回日({d_wd})且在有效期内")

    # --- R050: 套装组件逐项对应（支持明示列表 + 视觉矩阵） ---
    if rid == "R050":
        declared_comps = meta.get("declared_components") or []
        declared_map = {nfkc_strip(str(c["component_id"])): normalize_model(str(c["model"])) for c in declared_comps}
        s0 = scans[0]

        # 分支 A：视觉矩阵
        mat = s0.matrix or {}
        if mat.get("detected"):
            cells = mat.get("cells") or []
            row_labels = [nfkc_strip(r) for r in mat.get("row_labels", [])]
            col_labels = [nfkc_strip(c) for c in mat.get("col_labels", [])]
            if any(not x for x in row_labels) or any(not x for x in col_labels):
                return _pack(task, "ambiguous", "matrix_header_unreadable", "矩阵行头或列头未能完整识别，严禁猜测顺序")

            col_norm_map = {c: normalize_model(c) for c in col_labels}
            cell_by_rc = {(cell["row_label"], col_norm_map[cell["col_label"]]): cell for cell in cells}

            has_proven_mismatch = False
            mismatch_detail = ""
            has_unreadable = False

            # 1) 检查每个申报配对 (comp_id, model) 是否对应黑点
            for comp_id, dec_mod in declared_map.items():
                cell = cell_by_rc.get((comp_id, dec_mod))
                if cell is None:
                    has_proven_mismatch = True
                    mismatch_detail = f"矩阵缺少申报配对 ({comp_id}, {dec_mod})"
                    break
                if cell["status"] == "empty":
                    has_proven_mismatch = True
                    mismatch_detail = f"矩阵中申报配对 ({comp_id}, {cell['col_label']}) 为空白（无记录）"
                    break
                if cell["status"] == "unreadable":
                    has_unreadable = True

            # 2) 检查是否存在未申报的清晰黑点（错配）或其余不可读格
            if not has_proven_mismatch:
                for cell in cells:
                    key = (cell["row_label"], col_norm_map[cell["col_label"]])
                    is_expected = declared_map.get(key[0]) == key[1]
                    if cell["status"] == "dot" and not is_expected:
                        has_proven_mismatch = True
                        mismatch_detail = f"矩阵存在未申报的错配记录 ({cell['row_label']} -> {cell['col_label']})"
                        break
                    if cell["status"] == "unreadable":
                        has_unreadable = True

            if has_proven_mismatch:
                return _pack(task, "reject", "matrix_pair_mismatch", mismatch_detail)
            if has_unreadable:
                return _pack(task, "ambiguous", "matrix_cell_unreadable", "矩阵存在不可读斜纹格且未发现已证实错配，转人工复核")
            return _pack(task, "pass", "matrix_all_pairs_matched", "矩阵还原的全部组件与型号配对与申报清单逐项一致")

        # 分支 B：明示文本配对列表（如 "a → EDU-753"）
        found_pairs: dict[str, str] = {}
        for ln in s0.lines:
            m = PAIR_ARROW_RE.match(ln.text)
            if m:
                found_pairs[nfkc_strip(m.group(1))] = normalize_model(m.group(2))

        for comp_id, dec_mod in declared_map.items():
            if comp_id in found_pairs and found_pairs[comp_id] != dec_mod:
                return _pack(task, "reject", "component_pair_mismatch", f"组件「{comp_id}」配对型号与申报不符")
        missing_comps = [cid for cid in declared_map if cid not in found_pairs]
        if missing_comps:
            if s0.occlusion_boxes:
                return _pack(task, "ambiguous", "component_row_occluded", f"组件 {missing_comps} 所在行被遮挡不可读")
            return _pack(task, "reject", "missing_component_pair", f"证明组件表缺少申报组件：{missing_comps}")
        extra_comps = [cid for cid in found_pairs if cid not in declared_map]
        if extra_comps:
            return _pack(task, "reject", "extra_component_pair", f"证明组件表包含未申报组件：{extra_comps}")
        return _pack(task, "pass", "components_matched", "组件列表与申报清单逐项配对一致")

    # --- R060: 未定义阈值处理（红线：严禁偷借 B001 的 80/100mm 阈值） ---
    if rid == "R060":
        s0, f0 = parsed[0]
        model_items = f0.get("型号") or f0.get("主型号") or []
        has_hang_tag = any("附签" in ln.text for ln in s0.lines) or s0.is_hang_tag_layout
        # 区分模型在外包装上 vs 仅在附签上
        pkg_models = []
        tag_models = []
        for it in model_items:
            if has_hang_tag and it["bbox"][0] > 0.36:
                tag_models.append(it)
            else:
                pkg_models.append(it)

        if pkg_models:
            m0 = pkg_models[0]
            if m0["occluded"] or not m0["value"]:
                return _pack(task, "ambiguous", "occluded_package_model", "外包装型号区域被遮挡不可读")
            return _pack(task, "pass", "model_on_outer_package", f"外包装已清晰标注型号「{m0['value']}」")

        if tag_models:
            # 规则明确未定义「较小」尺寸范围 -> 绝不偷借 80/100mm，必须转人工 ambiguous
            return _pack(
                task,
                "ambiguous",
                "undefined_small_threshold_r060",
                "型号仅出现在附签上，但 R060 未定义「较小」的尺寸阈值（严禁借用 B001 阈值），转人工处理",
            )

        if s0.occlusion_boxes:
            return _pack(task, "ambiguous", "occluded_package_model", "外包装区域存在遮挡，无法确认是否缺型号")
        return _pack(task, "reject", "missing_model_everywhere", "外包装与附签均未标注型号")

    return _pack(task, "ambiguous", "unsupported_rule", f"未实现的规则 {rid}，降级转人工")


def run_naive_baseline(task: dict[str, Any], scans: list[Any]) -> dict[str, Any]:
    """零费用离线朴素基线（用于量化规则引擎 + 视觉结构解析的真实增益）。

    刻意模拟典型的初级关键词脚本局限：
    - B001 硬编码 100mm（无 v3.0/v3.1 版本隔离）、无遮挡启发式、不做日期合法性校验；
    - 无视觉几何（三角点标）与矩阵解析能力，进阶规则仅做粗文本检查或直接降级转人工。
    """
    rid = task["rule_id"]
    meta = task.get("metadata") or {}
    all_text = "\n".join(ln.text for s in scans for ln in s.lines)

    if rid == "B001":
        # 粗暴适用性检查（不做三值短路：缺字段直接当不适用）
        if meta.get("market") != "Q" or meta.get("category") != "桌面灯" or meta.get("power_mode") != "可充电":
            return _pack(task, "pass", "baseline_na", "基线：判定不适用", applicability="not_applicable")
        declared = str(meta.get("declared_model") or "")
        if declared and declared in all_text and "QLAB-" in all_text:
            return _pack(task, "pass", "baseline_keyword_hit", "基线：关键词命中型号与 QLAB 前缀")
        return _pack(task, "reject", "baseline_keyword_miss", "基线：关键词未命中")

    if rid == "R035":
        lang = str(meta.get("language_mode") or "")
        low = all_text.lower()
        ok = ("保持干燥" in all_text if lang in ("中文", "双语") else True) and (
            "keep dry" in low if lang in ("英文", "双语") else True
        )
        return _pack(task, "pass" if ok else "reject", "baseline_r035", "基线：忽略大小写的关键词匹配")

    if rid == "R010":
        declared = str(meta.get("declared_model") or "")
        return _pack(task, "pass" if (declared and declared in all_text) else "reject", "baseline_r010", "基线：全文子串匹配（未区分主/兼容型号）")

    # 其余复杂视觉/多条件进阶规则，朴素脚本无法处理 -> 全部保守转人工
    return _pack(task, "ambiguous", "baseline_fallback_ambiguous", f"基线：规则 {rid} 超出关键词脚本能力，转人工")
