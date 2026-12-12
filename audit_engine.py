"""Step 2：规则配置化与版本隔离预审引擎（落地 4 项核心技术契约）。

相比 Step 1 的升级点：
1. 规则参数外置：从 rules.json 按显式版本（如 B001@3.0 vs B001@3.1）读取阈值，零魔法数字硬编码
2. 输入契约隔离：适用性与物理尺寸只读申报表单 metadata，视觉事实只读材料图片
3. 遮挡双信号：文本线索（字段名在、值为空）+ 低方差灰块像素启发式（注释明确召回边界）
4. 多条件与优先级：适用性三值短路 -> 有效材料冲突优先 -> 已证实不满足(reject) -> 决定性未知(ambiguous) -> 全部满足(pass)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from advanced_rules import (
    audit_advanced_rule,
    detect_component_matrix,
    detect_triangle_dot,
    run_naive_baseline,
)
from step1_ocr_audit import (
    OCRLine,
    compare_model,
    get_ocr_engine,
    load_image_exif_normalized,
    nfkc_strip,
    normalize_model,
    quad_to_norm_xyxy,
)

DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "rules.json"
DECORATIVE_PREFIXES = ("包装资料", "证明文件", "档案", "运输记录", "批次备注", "练习资料")
KV_SPLIT_RE = re.compile(r"[:：]\s*")
_SCAN_MEM_CACHE: dict[tuple[str, int, int, str, str, int], "MaterialScan"] = {}


@dataclass
class MaterialScan:
    """单张材料图片的结构化扫描结果（纯数据结构，便于单测构造与真实图像复用）。"""

    material_id: str
    role: str  # "package_photos" | "certificate_pages"
    page_index: int
    lines: list[OCRLine] = field(default_factory=list)
    occlusion_boxes: list[list[float]] = field(default_factory=list)
    label_boxes: list[list[float]] = field(default_factory=list)
    is_hang_tag_layout: bool = False
    has_tag_connector: bool = False
    triangle_dot: dict[str, Any] = field(default_factory=dict)
    matrix: dict[str, Any] = field(default_factory=dict)


def load_rules_config(rules_path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    return json.loads(rules_path.read_text(encoding="utf-8"))


def diff_rule_versions(cfg: dict[str, Any], key_a: str, key_b: str) -> dict[str, Any]:
    """对比两个规则版本的外置参数差异，定位灰度影响范围。"""
    ra = cfg["rules"][key_a]
    rb = cfg["rules"][key_b]
    pa, pb = ra["parameters"], rb["parameters"]
    changed = []
    unchanged = []
    for k in sorted(set(pa) | set(pb)):
        if pa.get(k) != pb.get(k):
            changed.append({"parameter": k, "old": pa.get(k), "new": pb.get(k)})
        else:
            unchanged.append(k)
    return {"from": key_a, "to": key_b, "changed": changed, "unchanged": unchanged}


def parse_iso_date(text: str) -> dt.date | None:
    """真实公历日期解析（自动拦截 2029-02-30、2031-02-29 等非法公历日）。"""
    s = nfkc_strip(text)
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return None
    try:
        return dt.date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    except ValueError:
        return None


def eval_applicability(form_meta: dict[str, Any], expected_conds: dict[str, str]) -> tuple[str, str]:
    """契约 1：适用性三值短路判断（只读申报表单，严禁看图猜测）。
    - 任一已知字段明确不匹配 -> 立即短路返回 not_applicable（即使其他字段缺失也不变）
    - 无明确不匹配但存在缺失字段 -> 返回 unknown
    - 全部匹配 -> 返回 applicable
    """
    missing: list[str] = []
    for field_name, expected_val in expected_conds.items():
        raw = form_meta.get(field_name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            missing.append(field_name)
            continue
        if nfkc_strip(str(raw)) != nfkc_strip(expected_val):
            return (
                "not_applicable",
                f"申报表单 {field_name}=「{raw}」≠ 规则要求「{expected_val}」，规则明确不适用",
            )
    if missing:
        return "unknown", f"申报表单缺少适用性字段：{', '.join(missing)}（按输入契约严禁看图猜测）"
    return "applicable", "申报表单满足市场、类别与供电方式要求，规则适用"


def _is_decorative(text: str, bbox: list[float]) -> bool:
    t = nfkc_strip(text)
    if bbox[1] < 0.145 or bbox[1] > 0.86:
        return any(t.startswith(p) for p in DECORATIVE_PREFIXES)
    return False


def detect_gray_occlusion_boxes(rgb: np.ndarray) -> list[list[float]]:
    """契约 3：低方差中灰遮挡块启发式检测（输出归一化 xyxy）。
    已知边界与代价：对规整合成灰块/贴纸召回高且零成本；真实摄影中的手指、强反光遮挡需由 VLM 兜底。
    """
    h, w, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    mask = ((max_c >= 118) & (max_c <= 198) & (min_c >= 116) & ((max_c - min_c) <= 12)).astype(np.uint8) * 255

    roi = np.zeros_like(mask)
    roi[int(h * 0.145) : int(h * 0.86), int(w * 0.055) : int(w * 0.945)] = mask[
        int(h * 0.145) : int(h * 0.86), int(w * 0.055) : int(w * 0.945)
    ]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    clean = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)

    boxes: list[list[float]] = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area >= 400:
            boxes.append([round(x / w, 6), round(y / h, 6), round((x + bw) / w, 6), round((y + bh) / h, 6)])
    return boxes


def _detect_white_label_boxes(rgb: np.ndarray) -> list[list[float]]:
    """检测卡片内部的白色标签框（用于同标签核验与附签位置识别）。"""
    h, w, _ = rgb.shape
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


def _detect_hang_tag(rgb: np.ndarray, lines: list[OCRLine], label_boxes: list[list[float]]) -> tuple[bool, bool]:
    """检测是否为「外包装 + 独立附签」布局，以及间隙是否存在连接细线。"""
    if not any("外包装" in ln.text for ln in lines):
        return False, False
    right_tags = [b for b in label_boxes if b[0] > 0.36]
    if not right_tags:
        return True, False
    h, w, _ = rgb.shape
    tag = right_tags[0]
    x_start = max(int(w * 0.30), int((tag[0] - 0.10) * w))
    x_end = int(tag[0] * w)
    y_start = int(max(0.15, tag[1] - 0.05) * h)
    y_end = int(min(0.85, tag[3] + 0.05) * h)
    strip = rgb[y_start:y_end, x_start:x_end]
    if strip.size == 0:
        return True, False
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    connected = bool((gray < 100).any(axis=0).mean() > 0.60)
    return True, connected


def scan_material_image(
    image_path: Path,
    material_id: str,
    role: str,
    page_index: int = 1,
    use_cache: bool = True,
) -> MaterialScan:
    """扫描单张图片，在入口即统一输出归一化 xyxy 坐标（契约 2）。"""
    resolved = image_path.resolve()
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size, material_id, role, page_index)
    if use_cache and cache_key in _SCAN_MEM_CACHE:
        return _SCAN_MEM_CACHE[cache_key]

    pil_img = load_image_exif_normalized(resolved)
    w, h = pil_img.size
    rgb = np.array(pil_img)

    ocr = get_ocr_engine()
    raw_res, _ = ocr(rgb)
    lines: list[OCRLine] = []
    for quad, text, score in raw_res or []:
        try:
            bbox = quad_to_norm_xyxy(quad, w, h)
        except ValueError:
            continue
        clean = nfkc_strip(str(text))
        if not _is_decorative(clean, bbox):
            lines.append(OCRLine(text=clean, bbox=bbox, confidence=round(float(score), 4)))
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))

    occ_boxes = detect_gray_occlusion_boxes(rgb)
    label_boxes = _detect_white_label_boxes(rgb)
    is_tag, has_conn = _detect_hang_tag(rgb, lines, label_boxes)
    tri_dot = detect_triangle_dot(rgb) if len(lines) <= 2 else {}
    matrix_info = detect_component_matrix(rgb, lines)

    scan = MaterialScan(
        material_id=material_id,
        role=role,
        page_index=page_index,
        lines=lines,
        occlusion_boxes=occ_boxes,
        label_boxes=label_boxes,
        is_hang_tag_layout=is_tag,
        has_tag_connector=has_conn,
        triangle_dot=tri_dot,
        matrix=matrix_info,
    )
    if use_cache:
        _SCAN_MEM_CACHE[cache_key] = scan
    return scan


def _match_occlusion(line: OCRLine, occ_boxes: list[list[float]]) -> list[float] | None:
    """判断某字段行右侧或同行是否被灰色遮挡块覆盖，返回合并后的归一化 bbox。"""
    ly1, ly2 = line.bbox[1], line.bbox[3]
    for occ in occ_boxes:
        oy1, oy2 = occ[1], occ[3]
        overlap = min(ly2, oy2) - max(ly1, oy1)
        if overlap > min(ly2 - ly1, oy2 - oy1) * 0.35 and occ[0] >= line.bbox[0] - 0.02:
            return [
                round(min(line.bbox[0], occ[0]), 6),
                round(min(ly1, oy1), 6),
                round(max(line.bbox[2], occ[2]), 6),
                round(max(ly2, oy2), 6),
            ]
    return None


def _parse_fields(scan: MaterialScan) -> dict[str, list[dict[str, Any]]]:
    """将材料中的键值行解析为按字段名聚合的列表（保留重复字段以检测冲突，过滤带「作废」框）。"""
    # 定位哪些标签框内含有「作废」标记
    void_boxes: set[int] = set()
    for ln in scan.lines:
        if "作废" in ln.text:
            cx, cy = (ln.bbox[0] + ln.bbox[2]) / 2, (ln.bbox[1] + ln.bbox[3]) / 2
            for idx, lb in enumerate(scan.label_boxes):
                if lb[0] - 0.01 <= cx <= lb[2] + 0.01 and lb[1] - 0.01 <= cy <= lb[3] + 0.01:
                    void_boxes.add(idx)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for ln in scan.lines:
        if "作废" in ln.text:
            continue
        cx, cy = (ln.bbox[0] + ln.bbox[2]) / 2, (ln.bbox[1] + ln.bbox[3]) / 2
        box_idx = next(
            (
                i
                for i, lb in enumerate(scan.label_boxes)
                if lb[0] - 0.01 <= cx <= lb[2] + 0.01 and lb[1] - 0.01 <= cy <= lb[3] + 0.01
            ),
            None,
        )
        if box_idx is not None and box_idx in void_boxes:
            continue

        parts = KV_SPLIT_RE.split(ln.text, maxsplit=1)
        if len(parts) != 2:
            continue
        key, val = nfkc_strip(parts[0]), nfkc_strip(parts[1])
        occ_bbox = _match_occlusion(ln, scan.occlusion_boxes)
        is_occluded = (not val) or (occ_bbox is not None and not val)
        grouped.setdefault(key, []).append(
            {
                "key": key,
                "value": val,
                "occluded": is_occluded,
                "bbox": occ_bbox if occ_bbox is not None else ln.bbox,
                "confidence": ln.confidence,
                "box_idx": box_idx,
                "raw_text": ln.text,
            }
        )
    return grouped


def audit_b001(
    form_meta: dict[str, Any],
    scans: list[MaterialScan],
    rule_cfg: dict[str, Any],
) -> dict[str, Any]:
    """纯函数：按指定版本配置（B001@3.0 或 B001@3.1）执行完整预审。"""
    steps: list[dict[str, str]] = []
    evidence: list[dict[str, Any]] = []
    params = rule_cfg["parameters"]
    rule_id = rule_cfg["rule_id"]
    version = rule_cfg["version"]

    # 1. 适用性三值短路（只读申报表单）
    app, app_reason = eval_applicability(form_meta, rule_cfg["applicability"])
    steps.append({"step": "适用性三值短路", "result": app, "detail": app_reason})
    if app == "not_applicable":
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "pass",
            "applicability": "not_applicable",
            "reason_code": "rule_not_applicable",
            "reason": app_reason,
            "evidence": [],
            "trace_steps": steps,
        }
    if app == "unknown":
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "ambiguous",
            "applicability": "unknown",
            "reason_code": "applicability_unknown",
            "reason": app_reason,
            "evidence": [],
            "trace_steps": steps,
        }

    pkg_scans = [s for s in scans if s.role in ("package_photos", "tag_photos")]
    cert_scans = [s for s in scans if s.role == "certificate_pages"]
    if not pkg_scans or not cert_scans:
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "missing_required_material",
            "reason": "缺少包装实拍图或关联证明文件",
            "evidence": [],
            "trace_steps": steps,
        }

    pkg = pkg_scans[0]
    pkg_fields = _parse_fields(pkg)
    cert_parsed = [(c, _parse_fields(c)) for c in cert_scans]

    # 2. 特别冲突优先检查（B001 第 5-6 条：同包装有效标签多编号冲突 / 同号有效证明有效期冲突 -> 优先 ambiguous）
    pkg_codes_valid = {
        nfkc_strip(x["value"]) for x in pkg_fields.get("材料编号", []) if x["value"] and not x["occluded"]
    }
    if len(pkg_codes_valid) > 1:
        for item in pkg_fields.get("材料编号", []):
            evidence.append(
                {"material_id": pkg.material_id, "page_index": pkg.page_index, "fact": item["raw_text"], "bbox": item["bbox"]}
            )
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": "conflicting_package_codes",
            "reason": f"同一包装存在多份未作废标签且材料编号冲突：{sorted(pkg_codes_valid)}，优先转人工",
            "evidence": evidence,
            "trace_steps": steps + [{"step": "特别冲突检查", "result": "ambiguous", "detail": "同包装多编号冲突"}],
        }

    cert_ranges_by_code: dict[str, set[tuple[str, str]]] = {}
    for c_scan, c_f in cert_parsed:
        c_code = (c_f.get("材料编号") or [None])[0]
        c_s = (c_f.get("有效起始日") or [None])[0]
        c_e = (c_f.get("有效截止日") or [None])[0]
        if c_code and c_s and c_e and c_code["value"] and c_s["value"] and c_e["value"]:
            cert_ranges_by_code.setdefault(c_code["value"], set()).add((c_s["value"], c_e["value"]))
    for code_val, ranges in cert_ranges_by_code.items():
        if len(ranges) > 1:
            return {
                "rule_id": rule_id,
                "rule_version": version,
                "label": "ambiguous",
                "applicability": "applicable",
                "reason_code": "conflicting_certificate_dates",
                "reason": f"未作废同号证明文件（{code_val}）存在不同有效期，属于材料冲突，优先转人工",
                "evidence": evidence,
                "trace_steps": steps + [{"step": "特别冲突检查", "result": "ambiguous", "detail": "同号证明有效期冲突"}],
            }

    # 3. 收集证据并按「已证实不满足(reject) 优先于 未知/遮挡(ambiguous)」顺序核验
    reject_reasons: list[tuple[str, str]] = []
    ambiguous_reasons: list[tuple[str, str]] = []

    model_items = pkg_fields.get("型号") or pkg_fields.get("主型号") or []
    code_items = pkg_fields.get("材料编号") or []

    for it in model_items + code_items:
        evidence.append(
            {
                "material_id": pkg.material_id,
                "page_index": pkg.page_index,
                "fact": it["raw_text"] + ("（遮挡不可读）" if it["occluded"] else ""),
                "bbox": it["bbox"],
            }
        )

    if not model_items:
        reject_reasons.append(("missing_package_model", "包装标签明确缺少「型号」字段"))
    if not code_items:
        reject_reasons.append(("missing_package_code", "包装标签明确缺少「材料编号」字段"))

    # 3a. 包装型号四级比对（复用 Step 1）
    if model_items:
        m0 = model_items[0]
        if m0["occluded"]:
            ambiguous_reasons.append(("occluded_package_model", "包装「型号」字段被遮挡不可读（严禁按申报值脑补）"))
        else:
            m_lbl, m_code, m_msg = compare_model(m0["value"], str(form_meta.get("declared_model", "")), m0["confidence"])
            steps.append({"step": "型号四级比对", "result": m_lbl, "detail": m_msg})
            if m_lbl == "reject":
                reject_reasons.append((m_code, m_msg))
            elif m_lbl == "ambiguous":
                ambiguous_reasons.append((m_code, m_msg))

    # 3b. 包装材料编号格式与同标签核验
    code_regex = re.compile(params["material_code_regex"])
    if code_items:
        c0 = code_items[0]
        if c0["occluded"]:
            ambiguous_reasons.append(("occluded_package_code", "包装「材料编号」被遮挡不可读"))
        elif not code_regex.match(c0["value"]):
            msg = f"包装材料编号「{c0['value']}」不符合 {params['material_code_regex']} 格式"
            steps.append({"step": "编号格式校验", "result": "reject", "detail": msg})
            reject_reasons.append(("invalid_material_code", msg))
        else:
            steps.append({"step": "编号格式校验", "result": "pass", "detail": f"{c0['value']} 格式合法"})

    if model_items and code_items:
        b_m, b_c = model_items[0]["box_idx"], code_items[0]["box_idx"]
        if b_m is not None and b_c is not None and b_m != b_c:
            reject_reasons.append(("split_across_labels", "型号与材料编号分散在不同标签框内，未同标签展示"))

    # 3c. 载体与版本阈值（核心版本隔离点：v3.0=100mm vs v3.1=80mm，完全由 rules.json 驱动）
    threshold_mm = params["small_package_threshold_mm"]
    edge_mm = form_meta.get("package_longest_edge_mm")
    if pkg.is_hang_tag_layout:
        if edge_mm is None:
            ambiguous_reasons.append(("missing_edge_mm", "使用附签但申报表单缺少 package_longest_edge_mm"))
        elif float(edge_mm) >= float(threshold_mm):
            msg = (
                f"B001 v{version} 规定最长边 >= {threshold_mm}mm 须印制在外包装；"
                f"当前申报 {edge_mm}mm 使用了附签（违反 v{version} 载体阈值）"
            )
            steps.append({"step": f"版本载体阈值校验(v{version}:<{threshold_mm}mm)", "result": "reject", "detail": msg})
            reject_reasons.append(("carrier_threshold_violation", msg))
        elif not pkg.has_tag_connector:
            reject_reasons.append(("missing_tag_connector", "小包装使用附签但未同时显示附签与外包装连接关系"))
        else:
            steps.append(
                {
                    "step": f"版本载体阈值校验(v{version}:<{threshold_mm}mm)",
                    "result": "pass",
                    "detail": f"申报最长边 {edge_mm}mm < {threshold_mm}mm 且附签连接关系清晰",
                }
            )

    # 3d. 证明文件四字段、跨源编号与真实公历闭区间核验
    cert_scan, cert_fields = cert_parsed[0]
    c_code_it = (cert_fields.get("材料编号") or [None])[0]
    c_mod_it = (cert_fields.get("覆盖型号") or [None])[0]
    c_start_it = (cert_fields.get("有效起始日") or [None])[0]
    c_end_it = (cert_fields.get("有效截止日") or [None])[0]

    for it in (c_code_it, c_mod_it, c_start_it, c_end_it):
        if it:
            evidence.append(
                {
                    "material_id": cert_scan.material_id,
                    "page_index": cert_scan.page_index,
                    "fact": it["raw_text"] + ("（遮挡不可读）" if it["occluded"] else ""),
                    "bbox": it["bbox"],
                }
            )

    if not all([c_code_it, c_mod_it, c_start_it, c_end_it]):
        reject_reasons.append(("missing_certificate_fields", "证明文件缺少必填字段（编号/覆盖型号/有效起止日）"))
    else:
        # 跨源编号一致
        if c_code_it["occluded"]:
            ambiguous_reasons.append(("occluded_cert_code", "证明文件材料编号不可读"))
        elif code_items and not code_items[0]["occluded"] and c_code_it["value"] != code_items[0]["value"]:
            msg = f"包装材料编号「{code_items[0]['value']}」与证明文件编号「{c_code_it['value']}」不一致"
            steps.append({"step": "跨源编号一致性", "result": "reject", "detail": msg})
            reject_reasons.append(("cross_source_code_mismatch", msg))

        # 覆盖型号包含完整申报型号（禁通配符）
        if c_mod_it["occluded"]:
            ambiguous_reasons.append(("occluded_cert_models", "证明文件覆盖型号不可读"))
        else:
            listed = [nfkc_strip(x) for x in re.split(r"[,，、;/；\s]+", c_mod_it["value"]) if x.strip()]
            dec_norm = normalize_model(str(form_meta.get("declared_model", "")))
            if (not params["allow_wildcards_in_cert_models"] and any("*" in x or "系列" in x for x in listed)) or not any(
                normalize_model(x) == dec_norm for x in listed
            ):
                reject_reasons.append(
                    ("cert_model_not_covered", f"证明覆盖型号「{c_mod_it['value']}」未包含完整申报型号")
                )

        # 公历有效期闭区间（只用表单 review_date）
        if c_start_it["occluded"] or c_end_it["occluded"]:
            ambiguous_reasons.append(("occluded_cert_dates", "证明文件有效日期被遮挡不可读"))
        else:
            d_start = parse_iso_date(c_start_it["value"])
            d_end = parse_iso_date(c_end_it["value"])
            d_rev = parse_iso_date(str(form_meta.get("review_date", "")))
            if d_start is None or d_end is None:
                bad_d = c_start_it["value"] if d_start is None else c_end_it["value"]
                msg = f"证明文件日期「{bad_d}」不是合法公历日期"
                steps.append({"step": "公历有效期校验", "result": "reject", "detail": msg})
                reject_reasons.append(("invalid_calendar_date", msg))
            elif d_rev is None:
                ambiguous_reasons.append(("invalid_review_date", "申报缺少合法 review_date"))
            elif d_start > d_end or not (d_start <= d_rev <= d_end):
                msg = f"审核基准日 {d_rev} 不在证明有效期闭区间 [{d_start}, {d_end}] 内"
                steps.append({"step": "公历有效期校验", "result": "reject", "detail": msg})
                reject_reasons.append(("certificate_expired_or_inactive", msg))
            else:
                steps.append(
                    {"step": "公历有效期校验", "result": "pass", "detail": f"审核日 {d_rev} 位于闭区间 [{d_start}, {d_end}]"}
                )

    # 4. 严格按优先级裁决：已证实不满足(reject) 优先于 未知(ambiguous)
    if not evidence and pkg.label_boxes:
        evidence.append(
            {
                "material_id": pkg.material_id,
                "page_index": pkg.page_index,
                "fact": "包装标签检查区域",
                "bbox": pkg.label_boxes[0],
            }
        )

    if reject_reasons:
        code0, msg0 = reject_reasons[0]
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "reject",
            "applicability": "applicable",
            "reason_code": code0,
            "reason": msg0,
            "evidence": evidence,
            "trace_steps": steps,
        }
    if ambiguous_reasons:
        code0, msg0 = ambiguous_reasons[0]
        return {
            "rule_id": rule_id,
            "rule_version": version,
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": code0,
            "reason": msg0,
            "evidence": evidence,
            "trace_steps": steps,
        }

    return {
        "rule_id": rule_id,
        "rule_version": version,
        "label": "pass",
        "applicability": "applicable",
        "reason_code": "all_requirements_met",
        "reason": f"B001 v{version} 全部条件核验通过（阈值 <{threshold_mm}mm、型号、编号、证明闭区间均满足）",
        "evidence": evidence,
        "trace_steps": steps,
    }


def audit_task(
    task: dict[str, Any],
    scans: list[MaterialScan],
    rules_cfg: dict[str, Any] | None = None,
    override_version: str | None = None,
) -> dict[str, Any]:
    """统一规则调度入口：B001 走配置化版本引擎，R005–R060 走进阶规则判定器。"""
    cfg = rules_cfg or load_rules_config()
    rid = task["rule_id"]
    version = override_version or str(task["rule_version"])
    if rid == "B001":
        rule_key = f"B001@{version}"
        if rule_key not in cfg["rules"]:
            raise ValueError(f"rules.json 未配置 {rule_key}")
        form_meta = {**(task.get("metadata") or {}), "review_date": task.get("review_date"), "rule_version": version}
        return audit_b001(form_meta, scans, cfg["rules"][rule_key])
    return audit_advanced_rule(task, scans, _parse_fields, parse_iso_date)


def run_unit_from_dataset(
    unit_id: str,
    dataset_inputs_jsonl: Path,
    override_version: str | None = None,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> dict[str, Any]:
    """按公开集 audit_unit_id 加载表单与图片执行预审；支持 --override-version 实时对比版本灰度差异。"""
    rows = [json.loads(x) for x in dataset_inputs_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    task = next((r for r in rows if r["audit_unit_id"] == unit_id), None)
    if task is None:
        raise ValueError(f"未找到 audit_unit_id={unit_id}")

    cfg = load_rules_config(rules_path)
    base_dir = dataset_inputs_jsonl.parent
    scans = [
        scan_material_image(base_dir / m["relative_path"], m["material_id"], m["role"], int(m["page_index"]))
        for m in task["materials"]
    ]
    return audit_task(task, scans, cfg, override_version=override_version)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Step 2：规则配置化与版本隔离预审引擎")
    p.add_argument("--unit-id", help="公开开发集中的 audit_unit_id")
    p.add_argument(
        "--inputs",
        default="data/o2_public/03_公开开发集/inputs/audit_inputs.jsonl",
        help="audit_inputs.jsonl 路径",
    )
    p.add_argument("--override-version", choices=["3.0", "3.1"], help="强制指定 B001 版本以对比 100mm vs 80mm 差异")
    args = p.parse_args()

    if not args.unit_id:
        cfg_obj = load_rules_config()
        print(json.dumps(diff_rule_versions(cfg_obj, "B001@3.0", "B001@3.1"), ensure_ascii=False, indent=2))
    else:
        res = run_unit_from_dataset(args.unit_id, Path(args.inputs), override_version=args.override_version)
        print(json.dumps(res, ensure_ascii=False, indent=2))
