"""多模态商品审核流水线：支持 V0 基线 vs V1 规则+视觉工具增强版对比、推理链路留痕与精准 bbox 标注。"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from audit_copilot.audit.ocr_locator import (
    ImageAnalysis,
    TextLine,
    analyze_image,
    in_same_label_box,
    line_has_occlusion,
)
from audit_copilot.audit.verifier import (
    check_batch_code,
    check_weight_tolerance,
    eval_b001_applicability,
    is_valid_material_code,
    models_equal,
    nfkc_strip,
    parse_iso_date,
    parse_weight_to_grams,
)
from audit_copilot.rules.catalog import RuleSOP

KV_SPLIT_RE = re.compile(r"[:：]\s*")
ARROW_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*(?:->|→|=>|:|：)\s*([A-Za-z0-9_-]+)$")


def _extract_kv_lines(analysis: ImageAnalysis) -> list[dict[str, Any]]:
    """把 OCR 文本行拆解为 (key, value, line, occluded_bbox) 结构。"""
    out: list[dict[str, Any]] = []
    for ln in analysis.content_lines:
        occ_bbox = line_has_occlusion(ln, analysis.gray_occlusions)
        parts = KV_SPLIT_RE.split(ln.text, maxsplit=1)
        if len(parts) == 2:
            k, v = nfkc_strip(parts[0]), nfkc_strip(parts[1])
            is_occ = occ_bbox is not None and not v
            out.append(
                {
                    "key": k,
                    "value": v,
                    "line": ln,
                    "occluded": is_occ or (occ_bbox is not None),
                    "bbox": occ_bbox if occ_bbox is not None else ln.bbox,
                }
            )
        else:
            out.append(
                {
                    "key": "",
                    "value": ln.text,
                    "line": ln,
                    "occluded": occ_bbox is not None,
                    "bbox": occ_bbox if occ_bbox is not None else ln.bbox,
                }
            )
    return out


def _find_field(kvs: list[dict[str, Any]], key_names: tuple[str, ...]) -> dict[str, Any] | None:
    for item in kvs:
        if item["key"] in key_names:
            return item
    # 容错：部分行 OCR 丢失冒号，如 "型号 EDU-753"
    for item in kvs:
        txt = item["line"].text
        for kn in key_names:
            if txt.startswith(kn) and len(txt) > len(kn):
                rest = nfkc_strip(txt[len(kn) :].lstrip(":： "))
                return {
                    "key": kn,
                    "value": rest,
                    "line": item["line"],
                    "occluded": item["occluded"],
                    "bbox": item["bbox"],
                }
    return None


def _evidence(mid: str, page: int, fact: str, bbox: list[float] | None = None, quote: str = "") -> dict[str, Any]:
    ev: dict[str, Any] = {"material_id": mid, "page_index": page, "fact": fact}
    if bbox:
        ev["bbox"] = bbox
    if quote:
        ev["rule_quote"] = quote
    return ev


def _load_materials(task: dict[str, Any], input_dir: Path) -> list[tuple[dict[str, Any], ImageAnalysis]]:
    loaded: list[tuple[dict[str, Any], ImageAnalysis]] = []
    for m in task["materials"]:
        img_path = (input_dir / m["relative_path"]).resolve()
        loaded.append((m, analyze_image(img_path)))
    return loaded


def _audit_b001(
    task: dict[str, Any],
    rule: RuleSOP,
    materials: list[tuple[dict[str, Any], ImageAnalysis]],
    strategy: str,
) -> dict[str, Any]:
    meta = task["metadata"]
    steps: list[dict[str, str]] = []
    evidences: list[dict[str, Any]] = []

    # 1. 适用性检查
    app, app_reason = eval_b001_applicability(meta, rule.parameters)
    steps.append({"step": "适用性三值短路判断", "result": app, "detail": app_reason})
    if app == "not_applicable":
        return {
            "label": "pass",
            "applicability": "not_applicable",
            "reason_code": "rule_not_applicable",
            "reason": app_reason,
            "evidence": [],
            "trace_steps": steps,
        }
    if app == "unknown":
        return {
            "label": "ambiguous",
            "applicability": "unknown",
            "reason_code": "applicability_unknown",
            "reason": app_reason,
            "evidence": [],
            "trace_steps": steps,
        }

    pkg_mats = [(m, a) for m, a in materials if m["role"] == "package_photos"]
    cert_mats = [(m, a) for m, a in materials if m["role"] == "certificate_pages"]
    if not pkg_mats or not cert_mats:
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "missing_material",
            "reason": "缺少必需的包装实拍图或关联证明文件",
            "evidence": [],
            "trace_steps": steps,
        }

    pm, pa = pkg_mats[0]
    cm, ca = cert_mats[0]
    pkg_kvs = _extract_kv_lines(pa)
    cert_kvs = _extract_kv_lines(ca)

    # 2. 包装字段提取与校验
    model_item = _find_field(pkg_kvs, ("型号", "主型号"))
    code_item = _find_field(pkg_kvs, ("材料编号",))
    if model_item:
        evidences.append(
            _evidence(
                pm["material_id"],
                pm["page_index"],
                f"包装型号行：{model_item['line'].text}" + ("（存在遮挡）" if model_item["occluded"] else ""),
                model_item["bbox"],
                "包装上应清晰展示型号字段并与申报型号一致",
            )
        )
    if code_item:
        evidences.append(
            _evidence(
                pm["material_id"],
                pm["page_index"],
                f"包装材料编号行：{code_item['line'].text}",
                code_item["bbox"],
                "材料编号应采用 QLAB- 后接 6 位十进制数字",
            )
        )

    # V0 基线故意不区分遮挡/不隔离版本/不做公历非法日期校验（用于真实展示业务痛点与优化收益）
    if strategy == "v0_naive":
        threshold = 100  # V0 痛点 1：硬编码旧阈值 100mm，未按版本隔离 3.1 的 80mm
        if not model_item or not code_item:
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "v0_missing_field",
                "reason": "[V0 基线] 包装缺少型号或材料编号字段",
                "evidence": evidences or [_evidence(pm["material_id"], pm["page_index"], "包装图检查")],
                "trace_steps": steps + [{"step": "V0 朴素检查", "result": "reject", "detail": "缺字段"}],
            }
        # V0 痛点 2：被遮挡时直接用申报型号脑补，或误判为缺失驳回
        if model_item["occluded"] and not model_item["value"]:
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "v0_occlusion_misclassified",
                "reason": "[V0 基线] 未识别遮挡，误将不可读型号判为字段缺失驳回",
                "evidence": evidences,
                "trace_steps": steps + [{"step": "V0 朴素检查", "result": "reject", "detail": "遮挡误判为缺失"}],
            }
        if not is_valid_material_code(code_item["value"]):
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "invalid_code",
                "reason": f"[V0 基线] 包装材料编号格式不符：{code_item['value']}",
                "evidence": evidences,
                "trace_steps": steps,
            }
        if pa.is_hang_tag_layout and meta.get("package_longest_edge_mm", 999) >= threshold:
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "carrier_mismatch",
                "reason": f"[V0 基线] 使用附签但最长边 >= {threshold}mm",
                "evidence": evidences,
                "trace_steps": steps,
            }
        c_code = _find_field(cert_kvs, ("材料编号",))
        if c_code and nfkc_strip(c_code["value"]) != nfkc_strip(code_item["value"]):
            evidences.append(_evidence(cm["material_id"], cm["page_index"], f"证明编号：{c_code['value']}", c_code["bbox"]))
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "code_mismatch",
                "reason": "[V0 基线] 包装与证明编号不一致",
                "evidence": evidences,
                "trace_steps": steps,
            }
        # V0 痛点 3：用字符串比较日期，没做真实公历校验（导致 2029-02-30 漏放！）
        return {
            "label": "pass",
            "applicability": "applicable",
            "reason_code": "v0_pass",
            "reason": "[V0 基线] 文本匹配通过（未校验版本阈值变更与公历日期合法性）",
            "evidence": evidences,
            "trace_steps": steps + [{"step": "V0 朴素放行", "result": "pass", "detail": "跳过公历合法性与版本参数检查"}],
        }

    # --- V1 增强版：严格按 SOP 外置参数 + 确定性工具 + 精准转人工 ---
    if model_item is None:
        steps.append({"step": "包装字段核验", "result": "reject", "detail": "完整包装标签中明确缺少「型号」字段"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "missing_package_model",
            "reason": "包装标签中明确缺失「型号」字段",
            "evidence": evidences or [_evidence(pm["material_id"], pm["page_index"], "完整包装标签无型号字段", pa.label_boxes[0] if pa.label_boxes else None)],
            "trace_steps": steps,
        }
    if code_item is None:
        steps.append({"step": "包装字段核验", "result": "reject", "detail": "包装标签缺少「材料编号」字段"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "missing_package_code",
            "reason": "包装标签缺失「材料编号」字段",
            "evidence": evidences,
            "trace_steps": steps,
        }

    # 先查明确违规（编号格式、型号错配、载体阈值），同时记录不可读项
    has_unreadable_pkg = False
    unreadable_reasons: list[str] = []
    if model_item["occluded"] and not model_item["value"]:
        has_unreadable_pkg = True
        unreadable_reasons.append("包装「型号」值被灰色遮挡块覆盖，不可读（严禁按申报型号补全）")
    elif not models_equal(model_item["value"], str(meta.get("declared_model", ""))):
        steps.append({"step": "型号归一化核验", "result": "reject", "detail": f"包装型号 {model_item['value']} ≠ 申报型号 {meta.get('declared_model')}"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "model_mismatch",
            "reason": f"包装型号「{model_item['value']}」与申报型号「{meta.get('declared_model')}」不一致",
            "evidence": evidences,
            "trace_steps": steps,
        }
    else:
        steps.append({"step": "型号归一化核验", "result": "pass", "detail": f"包装型号 {model_item['value']} 与申报一致"})

    if code_item["occluded"] and not code_item["value"]:
        has_unreadable_pkg = True
        unreadable_reasons.append("包装「材料编号」被遮挡不可读")
    elif not is_valid_material_code(code_item["value"]):
        steps.append({"step": "材料编号格式校验", "result": "reject", "detail": f"{code_item['value']} 不满足 QLAB-6位数字"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "invalid_material_code",
            "reason": f"包装材料编号「{code_item['value']}」不符合 QLAB- 后接恰好 6 位数字格式",
            "evidence": evidences,
            "trace_steps": steps,
        }
    else:
        steps.append({"step": "材料编号格式校验", "result": "pass", "detail": f"{code_item['value']} 格式合法"})

    # 3. 载体与版本阈值校验（核心版本隔离点：3.0=100mm vs 3.1=80mm）
    threshold = rule.parameters.get("small_package_threshold_mm", 100)
    edge_mm = meta.get("package_longest_edge_mm")
    if pa.is_hang_tag_layout:
        if edge_mm is None:
            has_unreadable_pkg = True
            unreadable_reasons.append("使用附签但未申报 package_longest_edge_mm，无法核验载体阈值")
        elif edge_mm >= threshold:
            steps.append(
                {
                    "step": f"版本载体阈值校验 (v{rule.version}: <{threshold}mm 允许附签)",
                    "result": "reject",
                    "detail": f"申报最长边 {edge_mm}mm ≥ {threshold}mm，v{rule.version} 不允许使用附签，须印制在外包装",
                }
            )
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "carrier_threshold_violation",
                "reason": f"B001 v{rule.version} 要求最长边 ≥ {threshold}mm 须在外包装展示，当前 {edge_mm}mm 使用了附签",
                "evidence": evidences,
                "trace_steps": steps,
            }
        elif not pa.has_tag_connector:
            steps.append({"step": "附签连接关系核验", "result": "reject", "detail": "未见附签与外包装连接关系"})
            return {
                "label": "reject",
                "applicability": "applicable",
                "reason_code": "missing_tag_connector",
                "reason": "小包装使用附签但未显示附签与外包装连接关系",
                "evidence": evidences,
                "trace_steps": steps,
            }
        else:
            steps.append(
                {
                    "step": f"版本载体阈值校验 (v{rule.version}: <{threshold}mm 允许附签)",
                    "result": "pass",
                    "detail": f"申报最长边 {edge_mm}mm < {threshold}mm 且附签与外包装连接关系清晰",
                }
            )
    else:
        steps.append({"step": "载体位置核验", "result": "pass", "detail": "标签直接位于外包装上"})

    # 4. 证明文件四字段与跨源匹配校验
    c_code = _find_field(cert_kvs, ("材料编号",))
    c_models = _find_field(cert_kvs, ("覆盖型号",))
    c_start = _find_field(cert_kvs, ("有效起始日",))
    c_end = _find_field(cert_kvs, ("有效截止日",))

    for label_name, item in (("证明材料编号", c_code), ("覆盖型号", c_models), ("有效起始日", c_start), ("有效截止日", c_end)):
        if item:
            evidences.append(_evidence(cm["material_id"], cm["page_index"], f"{label_name}：{item['line'].text}", item["bbox"]))

    if not all([c_code, c_models, c_start, c_end]):
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "missing_cert_field",
            "reason": "证明文件缺少必填字段（材料编号/覆盖型号/有效起始日/有效截止日）",
            "evidence": evidences,
            "trace_steps": steps,
        }

    # 编号跨源一致
    if not code_item["occluded"] and nfkc_strip(c_code["value"]) != nfkc_strip(code_item["value"]):
        steps.append(
            {
                "step": "跨源编号一致性校验",
                "result": "reject",
                "detail": f"包装编号 {code_item['value']} ≠ 证明编号 {c_code['value']}",
            }
        )
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "cross_source_code_mismatch",
            "reason": f"包装材料编号「{code_item['value']}」与证明文件编号「{c_code['value']}」不一致",
            "evidence": evidences,
            "trace_steps": steps,
        }

    # 覆盖型号包含申报型号（禁止通配符）
    raw_models = [nfkc_strip(x) for x in re.split(r"[,，、;/；\s]+", c_models["value"]) if x.strip()]
    declared_m = str(meta.get("declared_model", ""))
    if any("*" in x or "系列" in x for x in raw_models) or not any(models_equal(x, declared_m) for x in raw_models):
        steps.append({"step": "证明覆盖型号校验", "result": "reject", "detail": f"覆盖型号 {raw_models} 未完整包含 {declared_m}"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "cert_model_not_covered",
            "reason": f"证明覆盖型号「{c_models['value']}」未包含完整申报型号「{declared_m}」",
            "evidence": evidences,
            "trace_steps": steps,
        }

    # 公历日期合法性与闭区间校验
    d_start = parse_iso_date(c_start["value"])
    d_end = parse_iso_date(c_end["value"])
    d_rev = parse_iso_date(task["review_date"])
    if d_start is None or d_end is None or d_rev is None:
        bad_str = c_start["value"] if d_start is None else c_end["value"]
        steps.append({"step": "公历有效期校验", "result": "reject", "detail": f"日期「{bad_str}」不是合法公历日期"})
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "invalid_calendar_date",
            "reason": f"证明文件日期「{bad_str}」不是合法公历日期",
            "evidence": evidences,
            "trace_steps": steps,
        }
    if d_start > d_end or not (d_start <= d_rev <= d_end):
        steps.append(
            {
                "step": "公历有效期校验",
                "result": "reject",
                "detail": f"审核日 {d_rev} 不在闭区间 [{d_start}, {d_end}] 内",
            }
        )
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "date_out_of_range",
            "reason": f"审核基准日 {d_rev} 不在证明有效期 [{d_start}, {d_end}] 闭区间内",
            "evidence": evidences,
            "trace_steps": steps,
        }
    steps.append({"step": "证明跨源与公历闭区间校验", "result": "pass", "detail": f"编号一致，审核日 {d_rev} 位于 [{d_start}, {d_end}]"})

    if has_unreadable_pkg:
        steps.append({"step": "人机分流决策", "result": "ambiguous", "detail": "；".join(unreadable_reasons)})
        return {
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": "occluded_required_field",
            "reason": "；".join(unreadable_reasons),
            "evidence": evidences,
            "trace_steps": steps,
        }

    return {
        "label": "pass",
        "applicability": "applicable",
        "reason_code": "all_requirements_met",
        "reason": f"B001 v{rule.version} 全部适用要求满足（载体、型号、编号、证明闭区间均通过）",
        "evidence": evidences,
        "trace_steps": steps,
    }


def _audit_r005(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    target_field = str(task["metadata"].get("target_field", "型号"))
    evidences: list[dict[str, Any]] = []
    steps: list[dict[str, str]] = []

    parsed = []
    for m, a in materials:
        kvs = _extract_kv_lines(a)
        tf = _find_field(kvs, (target_field,))
        anchor = _find_field(kvs, ("材料编号",))
        parsed.append((m, a, tf, anchor))

    # 主图（含遮挡的图或唯一一张图）与补图
    occluded_views = [x for x in parsed if x[2] and x[2]["occluded"] and not x[2]["value"]]
    clear_views = [x for x in parsed if x[2] and x[2]["value"] and not x[2]["occluded"]]

    for m, _, tf, anchor in parsed:
        if tf:
            evidences.append(_evidence(m["material_id"], m["page_index"], f"{target_field}行：{tf['line'].text}" + ("（遮挡）" if tf["occluded"] else ""), tf["bbox"]))
        if anchor:
            evidences.append(_evidence(m["material_id"], m["page_index"], f"锚点编号：{anchor['value']}", anchor["bbox"]))

    if not occluded_views and clear_views:
        steps.append({"step": "主图遮挡检查", "result": "pass", "detail": f"主图「{target_field}」无遮挡且清晰可读"})
        return {"label": "pass", "applicability": "applicable", "reason_code": "no_occlusion", "reason": f"主图目标字段「{target_field}」未被遮挡", "evidence": evidences, "trace_steps": steps}

    if strategy == "v0_naive":
        # V0 痛点：看到有第二张清晰图就直接放行，不核对业务锚点是否同一商品！
        if clear_views:
            return {"label": "pass", "applicability": "applicable", "reason_code": "v0_blind_supplement", "reason": "[V0 基线] 存在清晰补图即直接通过（未核对业务锚点）", "evidence": evidences, "trace_steps": steps}
        return {"label": "reject", "applicability": "applicable", "reason_code": "v0_no_supplement", "reason": "[V0 基线] 缺少补图", "evidence": evidences, "trace_steps": steps}

    if not clear_views:
        steps.append({"step": "遮挡补证核验", "result": "reject", "detail": "所有目标视图均被遮挡，无有效补图"})
        return {"label": "reject", "applicability": "applicable", "reason_code": "missing_clear_supplement", "reason": f"目标字段「{target_field}」被遮挡且未提供无遮挡补图", "evidence": evidences, "trace_steps": steps}

    # 核对业务锚点（如材料编号）确认补图身份
    occ_anchor = occluded_views[0][3]["value"] if occluded_views and occluded_views[0][3] else None
    sup_anchor = clear_views[0][3]["value"] if clear_views[0][3] else None
    if occ_anchor and sup_anchor:
        if nfkc_strip(occ_anchor) == nfkc_strip(sup_anchor):
            steps.append({"step": "业务锚点对齐", "result": "pass", "detail": f"主图与补图材料编号均为 {occ_anchor}，确认为同一目标"})
            return {"label": "pass", "applicability": "applicable", "reason_code": "supplement_verified", "reason": f"补图经业务锚点「{occ_anchor}」确认与被遮挡主图一致", "evidence": evidences, "trace_steps": steps}
        steps.append({"step": "业务锚点对齐", "result": "reject", "detail": f"主图编号 {occ_anchor} ≠ 补图编号 {sup_anchor}，补图属于其他商品"})
        return {"label": "reject", "applicability": "applicable", "reason_code": "supplement_wrong_target", "reason": f"补图编号「{sup_anchor}」与主图「{occ_anchor}」不同，属于其他标签", "evidence": evidences, "trace_steps": steps}

    steps.append({"step": "业务锚点对齐", "result": "ambiguous", "detail": "补图缺少共同业务锚点，无法确认是否同一商品，转人工"})
    return {"label": "ambiguous", "applicability": "applicable", "reason_code": "supplement_identity_unknown", "reason": "补图缺少业务锚点，无法确认与被遮挡主图为同一目标", "evidence": evidences, "trace_steps": steps}


def _audit_r010(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    declared = str(task["metadata"].get("declared_model", ""))
    m, a = materials[0]
    kvs = _extract_kv_lines(a)
    main_m = _find_field(kvs, ("主型号",))
    compat_m = _find_field(kvs, ("兼容型号",))
    evidences = []
    if main_m:
        evidences.append(_evidence(m["material_id"], m["page_index"], f"主型号行：{main_m['line'].text}" + ("（遮挡）" if main_m["occluded"] else ""), main_m["bbox"]))
    if compat_m:
        evidences.append(_evidence(m["material_id"], m["page_index"], f"兼容型号行：{compat_m['line'].text}", compat_m["bbox"]))

    if strategy == "v0_naive":
        # V0 痛点：全文搜索 declared_model，不管出现在「主型号」还是「兼容型号」里都直接放行！
        if declared.lower().replace("-", "") in a.full_text().lower().replace("-", "").replace(" ", ""):
            return {"label": "pass", "applicability": "applicable", "reason_code": "v0_substring_hit", "reason": "[V0 基线] 全文命中申报型号（未区分主型号与兼容型号）", "evidence": evidences, "trace_steps": [{"step": "V0 全文检索", "result": "pass", "detail": "命中字符串"}]}
        return {"label": "reject", "applicability": "applicable", "reason_code": "v0_miss", "reason": "[V0 基线] 未找到申报型号", "evidence": evidences, "trace_steps": []}

    if not main_m:
        return {"label": "reject", "applicability": "applicable", "reason_code": "missing_main_model", "reason": "包装缺少「主型号」字段", "evidence": evidences, "trace_steps": [{"step": "主型号定位", "result": "reject", "detail": "未见主型号"}]}
    if main_m["occluded"] and not main_m["value"]:
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "main_model_occluded", "reason": "主型号被遮挡不可读，不得用兼容型号补全", "evidence": evidences, "trace_steps": [{"step": "主型号核验", "result": "ambiguous", "detail": "主型号不可读，转人工"}]}
    if models_equal(main_m["value"], declared):
        return {"label": "pass", "applicability": "applicable", "reason_code": "main_model_matched", "reason": f"主型号「{main_m['value']}」经归一化后与申报型号「{declared}」一致", "evidence": evidences, "trace_steps": [{"step": "主型号归一化比对", "result": "pass", "detail": f"{main_m['value']} == {declared}"}]}
    return {"label": "reject", "applicability": "applicable", "reason_code": "only_in_compatible", "reason": f"主型号「{main_m['value']}」与申报「{declared}」不匹配（仅出现在兼容型号中不满足要求）", "evidence": evidences, "trace_steps": [{"step": "主型号与兼容型号分离核验", "result": "reject", "detail": "主型号不匹配"}]}


def _audit_r014(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    m, a = materials[0]
    kvs = _extract_kv_lines(a)
    batch = _find_field(kvs, ("批次号",))
    evidences = [_evidence(m["material_id"], m["page_index"], f"批次号行：{batch['line'].text}" + ("（遮挡）" if batch["occluded"] else ""), batch["bbox"])] if batch else []

    if not batch:
        return {"label": "reject", "applicability": "applicable", "reason_code": "missing_batch", "reason": "包装缺少批次号字段", "evidence": evidences, "trace_steps": []}
    if batch["occluded"] and not batch["value"]:
        if strategy == "v0_naive":
            return {"label": "reject", "applicability": "applicable", "reason_code": "v0_empty_batch", "reason": "[V0 基线] 未识别遮挡误判缺失", "evidence": evidences, "trace_steps": []}
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "batch_occluded", "reason": "批次号被遮挡不可读，转人工复核", "evidence": evidences, "trace_steps": [{"step": "批次号可见性", "result": "ambiguous", "detail": "灰色遮挡覆盖"}]}

    if strategy == "v0_naive":
        # V0 痛点：只用粗正则 \d{8}-\d+，不查真实闰年（放行 2031-02-29）且不限 3 位流水号
        if re.match(r"^\d{8}-\d+$", batch["value"]):
            return {"label": "pass", "applicability": "applicable", "reason_code": "v0_regex_pass", "reason": "[V0 基线] 粗正则通过（未校验闰年与3位限制）", "evidence": evidences, "trace_steps": []}
        return {"label": "reject", "applicability": "applicable", "reason_code": "v0_regex_fail", "reason": "[V0 基线] 格式不符", "evidence": evidences, "trace_steps": []}

    ok, detail = check_batch_code(batch["value"])
    return {
        "label": "pass" if ok else "reject",
        "applicability": "applicable",
        "reason_code": "batch_valid" if ok else "batch_invalid",
        "reason": detail,
        "evidence": evidences,
        "trace_steps": [{"step": "真实公历日期与3位流水号校验", "result": "pass" if ok else "reject", "detail": detail}],
    }


def _audit_r021(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    m, a = materials[0]
    kvs = _extract_kv_lines(a)
    model_item = _find_field(kvs, ("型号", "主型号"))
    code_item = _find_field(kvs, ("材料编号",))
    evidences = []
    if model_item:
        evidences.append(_evidence(m["material_id"], m["page_index"], f"型号：{model_item['line'].text}", model_item["bbox"]))
    if code_item:
        evidences.append(_evidence(m["material_id"], m["page_index"], f"材料编号：{code_item['line'].text}", code_item["bbox"]))

    if strategy == "v0_naive":
        if not model_item or not code_item:
            return {"label": "reject", "applicability": "applicable", "reason_code": "missing_field", "reason": "[V0 基线] 缺少型号或材料编号字段", "evidence": evidences or [_evidence(m["material_id"], m["page_index"], "标签内缺少字段")], "trace_steps": []}
        # V0 痛点：纯看 OCR 文字都在同一张图里就判 pass，忽略标签边框分隔和边框遮挡！
        return {"label": "pass", "applicability": "applicable", "reason_code": "v0_same_image_pass", "reason": "[V0 基线] 同一图片出现两字段即判通过（未检测独立标签边框）", "evidence": evidences, "trace_steps": []}

    # V1 先检边框遮挡（边框被灰色条遮挡时可能同时切掉字头，不可误判为缺失字段！）
    if a.is_border_occluded:
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "border_occluded", "reason": "标签边框被遮挡，无法确认型号与材料编号是否位于同一标签", "evidence": evidences or [_evidence(m["material_id"], m["page_index"], "标签边框区域存在遮挡条", a.gray_occlusions[0])], "trace_steps": [{"step": "标签边框完整性检查", "result": "ambiguous", "detail": "检测到边框遮挡条，转人工"}]}

    if not model_item or not code_item:
        return {"label": "reject", "applicability": "applicable", "reason_code": "missing_field", "reason": "完整标签中缺少型号或材料编号字段", "evidence": evidences or [_evidence(m["material_id"], m["page_index"], "标签内缺少材料编号")], "trace_steps": [{"step": "字段存在性检查", "result": "reject", "detail": "缺少必需字段"}]}

    same = in_same_label_box(model_item["line"].bbox, code_item["line"].bbox, a.label_boxes)
    if same is True:
        return {"label": "pass", "applicability": "applicable", "reason_code": "same_label_confirmed", "reason": "型号与材料编号位于同一可辨认边框的标签内", "evidence": evidences, "trace_steps": [{"step": "同标签框归属检查", "result": "pass", "detail": "归属同一白色标签框"}]}
    if same is False:
        return {"label": "reject", "applicability": "applicable", "reason_code": "split_labels", "reason": "型号与材料编号分散在两张独立边框的标签上", "evidence": evidences, "trace_steps": [{"step": "同标签框归属检查", "result": "reject", "detail": "检测到两个独立标签框"}]}
    return {"label": "ambiguous", "applicability": "applicable", "reason_code": "label_boundary_unclear", "reason": "无法确认标签边界归属", "evidence": evidences, "trace_steps": []}


def _audit_r026(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    m, a = materials[0]
    info = a.triangle_dot
    ev = [_evidence(m["material_id"], m["page_index"], f"三角点标视觉检测：{info}", info.get("bbox"))]

    if strategy == "v0_naive":
        # V0 痛点：OCR 读不出图形，盲目返回 pass 或 ambiguous
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "v0_no_icon_check", "reason": "[V0 基线] 纯文本方案无法校验几何图形，全部转人工", "evidence": ev, "trace_steps": []}

    if not info.get("detected") or not info.get("has_triangle"):
        return {"label": "reject", "applicability": "applicable", "reason_code": "missing_triangle", "reason": "未检测到闭合三角形边框", "evidence": ev, "trace_steps": [{"step": "三角点标结构核验", "result": "reject", "detail": "缺少三角形边框"}]}
    inside = info.get("inside_dots", 0)
    outside = info.get("outside_dots", 0)
    if inside == 1 and outside == 0:
        return {"label": "pass", "applicability": "applicable", "reason_code": "icon_valid", "reason": "闭合三角形框内恰好包含 1 个实心点", "evidence": ev, "trace_steps": [{"step": "三角点标结构核验", "result": "pass", "detail": "框内 1 点、框外 0 点"}]}
    return {
        "label": "reject",
        "applicability": "applicable",
        "reason_code": "icon_invalid_dots",
        "reason": f"三角点标不符合要求（框内实心点数={inside}，框外实心点数={outside}，要求框内恰好 1 点）",
        "evidence": ev,
        "trace_steps": [{"step": "三角点标结构核验", "result": "reject", "detail": f"inside={inside}, outside={outside}"}],
    }


def _audit_r035(task: dict[str, Any], rule: RuleSOP, materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    lang = str(task["metadata"].get("language_mode", ""))
    zh_req = rule.parameters.get("zh_phrase", "保持干燥")
    en_req = rule.parameters.get("en_phrase", "Keep dry")
    m, a = materials[0]
    txt = a.full_text()
    ev = [_evidence(m["material_id"], m["page_index"], f"识别文案：{txt.replace(chr(10), ' | ')}", a.content_lines[0].bbox if a.content_lines else None)]

    if strategy == "v0_naive":
        # V0 痛点：忽略英文大小写（放行 keep dry）
        has_zh = zh_req in txt
        has_en_ci = en_req.lower() in txt.lower()
        ok = (lang == "中文" and has_zh) or (lang == "英文" and has_en_ci) or (lang == "双语" and has_zh and has_en_ci)
        return {"label": "pass" if ok else "reject", "applicability": "applicable", "reason_code": "v0_lang_check", "reason": "[V0 基线] 忽略大小写语言比对", "evidence": ev, "trace_steps": []}

    has_zh = zh_req in txt
    has_en_exact = en_req in txt
    if lang == "中文":
        ok = has_zh
        detail = f"中文模式：{'命中' if has_zh else '缺失'}「{zh_req}」"
    elif lang == "英文":
        ok = has_en_exact
        detail = f"英文模式：{'精确命中' if has_en_exact else '未精确命中（注意大小写）'}「{en_req}」"
    elif lang == "双语":
        ok = has_zh and has_en_exact
        detail = f"双语模式：中文={'有' if has_zh else '缺'}，英文精确匹配={'有' if has_en_exact else '缺'}"
    else:
        return {"label": "ambiguous", "applicability": "unknown", "reason_code": "language_mode_unknown", "reason": "缺少 language_mode 声明", "evidence": [], "trace_steps": []}

    return {"label": "pass" if ok else "reject", "applicability": "applicable", "reason_code": "lang_ok" if ok else "lang_mismatch", "reason": detail, "evidence": ev, "trace_steps": [{"step": "精确语言与大小写核验", "result": "pass" if ok else "reject", "detail": detail}]}


def _audit_r041(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    ctx = task["metadata"].get("material_context", {})
    weights: dict[str, Any] = {}
    evidences: list[dict[str, Any]] = []
    occluded_faces: list[str] = []

    for m, a in materials:
        face = ctx.get(m["material_id"], {}).get("face_id", m["material_id"])
        kvs = _extract_kv_lines(a)
        w_item = _find_field(kvs, ("重量", "标称重量", "净重", "毛重"))
        if w_item is None:
            # 退回匹配含 g/kg 的文本行
            for ln in a.content_lines:
                if parse_weight_to_grams(ln.text) is not None:
                    w_item = {"line": ln, "value": ln.text, "occluded": line_has_occlusion(ln, a.gray_occlusions) is not None, "bbox": ln.bbox}
                    break
        if w_item:
            evidences.append(_evidence(m["material_id"], m["page_index"], f"{face}面重量：{w_item['line'].text}" + ("（遮挡）" if w_item["occluded"] else ""), w_item["bbox"]))
            if w_item["occluded"] and parse_weight_to_grams(w_item["value"]) is None:
                occluded_faces.append(face)
            else:
                g_val = parse_weight_to_grams(w_item["value"])
                if g_val is not None:
                    weights[face] = g_val
        elif a.gray_occlusions:
            occluded_faces.append(face)
            evidences.append(_evidence(m["material_id"], m["page_index"], f"{face}面重量区域被遮挡不可读", a.gray_occlusions[0]))

    if occluded_faces or len(weights) < 2:
        if strategy == "v0_naive":
            return {"label": "reject", "applicability": "applicable", "reason_code": "v0_missing_weight", "reason": "[V0 基线] 未区分不可读与缺失", "evidence": evidences, "trace_steps": []}
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "weight_unreadable", "reason": f"存在重量不可读面（{', '.join(occluded_faces) or '缺面'}），转人工", "evidence": evidences, "trace_steps": [{"step": "双面重量提取", "result": "ambiguous", "detail": "一侧不可读"}]}

    vals = list(weights.values())
    if strategy == "v0_naive":
        # V0 痛点：没换算 g/kg 直接比数字，或严格要求相等不允许 1% 容差
        ok = vals[0] == vals[1]
        return {"label": "pass" if ok else "reject", "applicability": "applicable", "reason_code": "v0_exact_only", "reason": "[V0 基线] 未启用 1% 容差公式", "evidence": evidences, "trace_steps": []}

    ok, detail = check_weight_tolerance(vals[0], vals[1])
    return {"label": "pass" if ok else "reject", "applicability": "applicable", "reason_code": "weight_ok" if ok else "weight_exceeds_tolerance", "reason": detail, "evidence": evidences, "trace_steps": [{"step": "g/kg 精确换算与 1% 闭区间容差校验", "result": "pass" if ok else "reject", "detail": detail}]}


def _audit_r048(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    m, a = materials[0]
    kvs = _extract_kv_lines(a)
    issue = _find_field(kvs, ("签发日", "签发日期"))
    start = _find_field(kvs, ("有效起始日",))
    end = _find_field(kvs, ("有效截止日",))
    evidences = []
    for name, item in (("签发日", issue), ("有效起始日", start), ("有效截止日", end)):
        if item:
            evidences.append(_evidence(m["material_id"], m["page_index"], f"{name}：{item['value']}", item["bbox"]))

    d_rev = parse_iso_date(task["review_date"])
    d_withdraw = parse_iso_date(str(task["metadata"].get("withdrawal_date", "")))
    d_issue = parse_iso_date(issue["value"]) if issue else None
    d_start = parse_iso_date(start["value"]) if start else None
    d_end = parse_iso_date(end["value"]) if end else None

    if strategy == "v0_naive":
        # V0 痛点：没查「撤回日早于签发日」的规则时间矛盾，且边界 >= 错写成 >
        if d_withdraw and d_rev and d_rev > d_withdraw:
            return {"label": "reject", "applicability": "applicable", "reason_code": "v0_after_withdraw", "reason": "[V0 基线] 晚于撤回日", "evidence": evidences, "trace_steps": []}
        return {"label": "pass", "applicability": "applicable", "reason_code": "v0_pass", "reason": "[V0 基线] 未检测撤回当天失效及撤回早于签发矛盾", "evidence": evidences, "trace_steps": []}

    # 1. 先查规则定义的时间矛盾：撤回日合法但早于签发日 -> ambiguous
    if d_withdraw and d_issue and d_withdraw < d_issue:
        return {
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": "withdrawal_before_issue_conflict",
            "reason": f"撤回日 {d_withdraw} 早于签发日 {d_issue}，属于规则定义的时间逻辑矛盾，转人工",
            "evidence": evidences,
            "trace_steps": [{"step": "撤回日与签发日时序检查", "result": "ambiguous", "detail": f"{d_withdraw} < {d_issue}"}],
        }
    # 2. 撤回日当天及之后失效 -> reject
    if d_withdraw and d_rev and d_rev >= d_withdraw:
        return {
            "label": "reject",
            "applicability": "applicable",
            "reason_code": "withdrawn_effective",
            "reason": f"审核日 {d_rev} 在撤回日 {d_withdraw} 当天或之后，证明已失效",
            "evidence": evidences,
            "trace_steps": [{"step": "撤回日边界校验", "result": "reject", "detail": f"{d_rev} >= {d_withdraw}"}],
        }
    # 3. 审核日早于撤回日，继续按有效期闭区间判断
    if d_start and d_end and d_rev and d_start <= d_rev <= d_end:
        return {
            "label": "pass",
            "applicability": "applicable",
            "reason_code": "valid_before_withdrawal",
            "reason": f"审核日 {d_rev} 早于撤回日 {d_withdraw} 且位于有效期 [{d_start}, {d_end}] 内",
            "evidence": evidences,
            "trace_steps": [{"step": "撤回日与有效期联合校验", "result": "pass", "detail": f"{d_rev} < {d_withdraw} 且有效"}],
        }
    return {"label": "reject", "applicability": "applicable", "reason_code": "expired", "reason": "证明不在有效期内", "evidence": evidences, "trace_steps": []}


def _audit_r050(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    declared_list = task["metadata"].get("declared_components", [])
    declared_map = {nfkc_strip(str(c["component_id"])): str(c["model"]) for c in declared_list}
    m, a = materials[0]
    evidences: list[dict[str, Any]] = []

    if strategy == "v0_naive":
        # V0 痛点：不支持矩阵表，且列表式只检查型号集合不检查 component_id 逐项配对
        if a.matrix.get("detected"):
            return {"label": "ambiguous", "applicability": "applicable", "reason_code": "v0_no_matrix", "reason": "[V0 基线] 无法解析组件对应矩阵，全部转人工", "evidence": [_evidence(m["material_id"], m["page_index"], "矩阵图未解析")], "trace_steps": []}
        txt = a.full_text()
        ok = all(mod in txt for mod in declared_map.values())
        return {"label": "pass" if ok else "reject", "applicability": "applicable", "reason_code": "v0_bag_of_models", "reason": "[V0 基线] 仅检查型号文字是否出现（未核对组件 ID 配对）", "evidence": [_evidence(m["material_id"], m["page_index"], txt)], "trace_steps": []}

    # 情况 A：矩阵图
    if a.matrix.get("detected"):
        cells = a.matrix["cells"]
        by_row: dict[str, list[dict[str, Any]]] = {}
        for cell in cells:
            by_row.setdefault(cell["row"], []).append(cell)

        proven_wrong: list[str] = []
        unknown_items: list[str] = []
        for comp_id, exp_model in declared_map.items():
            row_cells = by_row.get(comp_id, [])
            if not row_cells:
                proven_wrong.append(f"矩阵缺少组件行 {comp_id}")
                continue
            target_cell = next((c for c in row_cells if models_equal(c["col"], exp_model)), None)
            wrong_dots = [c for c in row_cells if c["state"] == "dot" and not models_equal(c["col"], exp_model)]
            if wrong_dots:
                evidences.append(_evidence(m["material_id"], m["page_index"], f"矩阵错配：{comp_id} 指向 {wrong_dots[0]['col']}（申报应为 {exp_model}）", wrong_dots[0]["bbox"]))
                proven_wrong.append(f"组件 {comp_id} 错配到 {wrong_dots[0]['col']}")
            if target_cell is None:
                proven_wrong.append(f"矩阵缺少申报型号列 {exp_model}")
            elif target_cell["state"] == "dot":
                evidences.append(_evidence(m["material_id"], m["page_index"], f"矩阵匹配：({comp_id}, {target_cell['col']})=黑点", target_cell["bbox"]))
            elif target_cell["state"] == "empty":
                evidences.append(_evidence(m["material_id"], m["page_index"], f"矩阵缺失：({comp_id}, {target_cell['col']})=空白", target_cell["bbox"]))
                proven_wrong.append(f"组件 {comp_id} 未与 {exp_model} 建立记录")
            elif target_cell["state"] == "occluded":
                evidences.append(_evidence(m["material_id"], m["page_index"], f"矩阵遮挡：({comp_id}, {target_cell['col']})=斜纹不可读", target_cell["bbox"]))
                unknown_items.append(f"({comp_id}, {exp_model}) 格被遮挡")

        # 总则优先级：已证实错配优先于其他未知！
        if proven_wrong:
            return {"label": "reject", "applicability": "applicable", "reason_code": "matrix_mismatch", "reason": "；".join(proven_wrong), "evidence": evidences, "trace_steps": [{"step": "矩阵逐项配对与错配优先裁决", "result": "reject", "detail": "；".join(proven_wrong)}]}
        if unknown_items:
            return {"label": "ambiguous", "applicability": "applicable", "reason_code": "matrix_occluded", "reason": "；".join(unknown_items) + "，无已证实错配，转人工", "evidence": evidences, "trace_steps": [{"step": "矩阵逐项配对", "result": "ambiguous", "detail": "；".join(unknown_items)}]}
        return {"label": "pass", "applicability": "applicable", "reason_code": "matrix_matched", "reason": "矩阵中全部组件 ID 与申报型号逐项精确对应", "evidence": evidences, "trace_steps": [{"step": "矩阵逐项配对", "result": "pass", "detail": f"全部 {len(declared_map)} 项匹配"}]}

    # 情况 B：明示列表（如 "a → EDU-753"）
    found_pairs: dict[str, str] = {}
    occluded_comp: set[str] = set()
    for ln in a.content_lines:
        occ = line_has_occlusion(ln, a.gray_occlusions)
        evidences.append(_evidence(m["material_id"], m["page_index"], f"组件表行：{ln.text}" + ("（遮挡）" if occ else ""), occ or ln.bbox))
        m_arrow = ARROW_RE.match(ln.text)
        if m_arrow:
            cid, mod = m_arrow.groups()
            found_pairs[cid] = mod
        elif occ:
            # 如 "b -> [GRAY]"
            m_left = re.match(r"^([A-Za-z0-9_-]+)\s*(?:->|→|=>|:|：)?", ln.text)
            if m_left:
                occluded_comp.add(m_left.group(1))

    # 若整行被遮挡（连左侧组件名也被挡），gray_occlusions 仍有未归属遮挡块
    has_unmatched_occ = len(a.gray_occlusions) > len(occluded_comp)

    proven_wrong = []
    unknown_items = []
    for cid, exp_mod in declared_map.items():
        if cid in found_pairs:
            if not models_equal(found_pairs[cid], exp_mod):
                proven_wrong.append(f"组件 {cid} 对应 {found_pairs[cid]} ≠ 申报 {exp_mod}")
        elif cid in occluded_comp or has_unmatched_occ:
            unknown_items.append(f"组件 {cid} 对应关系被遮挡不可读")
        else:
            proven_wrong.append(f"组件表明确缺失组件 {cid}")

    if proven_wrong:
        return {"label": "reject", "applicability": "applicable", "reason_code": "component_pair_mismatch", "reason": "；".join(proven_wrong), "evidence": evidences, "trace_steps": [{"step": "组件逐项配对核验", "result": "reject", "detail": "；".join(proven_wrong)}]}
    if unknown_items:
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "component_occluded", "reason": "；".join(unknown_items), "evidence": evidences, "trace_steps": [{"step": "组件逐项配对核验", "result": "ambiguous", "detail": "；".join(unknown_items)}]}
    return {"label": "pass", "applicability": "applicable", "reason_code": "components_matched", "reason": "组件表中全部 component_id 与型号逐项一致", "evidence": evidences, "trace_steps": [{"step": "组件逐项配对核验", "result": "pass", "detail": "全部逐项匹配"}]}


def _audit_r060(task: dict[str, Any], materials: list[tuple[dict[str, Any], ImageAnalysis]], strategy: str) -> dict[str, Any]:
    """R060 语义缺口规则：不依赖「较小」定义的分支正常判 pass/reject；仅型号在附签上时触发未定义阈值缺口 -> ambiguous。"""
    evidences: list[dict[str, Any]] = []
    has_outer_model = False
    has_tag_model = False
    has_occluded_outer = False

    for m, a in materials:
        kvs = _extract_kv_lines(a)
        mod = _find_field(kvs, ("型号", "主型号"))
        if a.is_hang_tag_layout:
            if mod and mod["value"]:
                has_tag_model = True
                evidences.append(_evidence(m["material_id"], m["page_index"], f"附签上可见型号：{mod['line'].text}", mod["bbox"]))
        else:
            if mod and mod["value"] and not mod["occluded"]:
                has_outer_model = True
                evidences.append(_evidence(m["material_id"], m["page_index"], f"外包装上直接可见型号：{mod['line'].text}", mod["bbox"]))
            elif (mod and mod["occluded"]) or a.gray_occlusions:
                has_occluded_outer = True
                evidences.append(_evidence(m["material_id"], m["page_index"], "外包装型号区域存在遮挡，无法确认是否已印在外包装", mod["bbox"] if mod else a.gray_occlusions[0]))
            else:
                evidences.append(_evidence(m["material_id"], m["page_index"], "外包装清晰可见但无型号字段", a.label_boxes[0] if a.label_boxes else None))

    if strategy == "v0_naive":
        # V0 痛点：擅自借用 B001 的 80mm 补齐 R060 未定义的「较小」阈值！
        edge = task["metadata"].get("package_longest_edge_mm", 999)
        if has_outer_model or (has_tag_model and edge < 80):
            return {"label": "pass", "applicability": "applicable", "reason_code": "v0_borrowed_threshold", "reason": "[V0 基线] 擅自借用 80mm 阈值放行附签（违反语义缺口禁令）", "evidence": evidences, "trace_steps": []}
        return {"label": "reject", "applicability": "applicable", "reason_code": "v0_no_model", "reason": "[V0 基线] 未满足", "evidence": evidences, "trace_steps": []}

    if has_outer_model:
        return {"label": "pass", "applicability": "applicable", "reason_code": "outer_package_pass", "reason": "型号直接位于外包装上，不依赖「较小」定义即可判定通过", "evidence": evidences, "trace_steps": [{"step": "R060 非缺口分支核验", "result": "pass", "detail": "外包装已直接展示型号"}]}
    if has_occluded_outer:
        return {"label": "ambiguous", "applicability": "applicable", "reason_code": "outer_path_unknown", "reason": "外包装型号路径被遮挡无法确认，转人工复核", "evidence": evidences, "trace_steps": [{"step": "R060 路径可见性检查", "result": "ambiguous", "detail": "外包装路径未知"}]}
    if has_tag_model:
        return {
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": "undefined_small_threshold_gap",
            "reason": "型号仅位于附签上，触发 R060 未定义「较小」阈值语义缺口（严禁借用其他规则 80/100mm 补齐），转人工并提交规则澄清",
            "evidence": evidences,
            "trace_steps": [{"step": "R060 语义缺口拦截", "result": "ambiguous", "detail": "拒绝编造「较小」阈值，安全转人工"}],
        }
    return {"label": "reject", "applicability": "applicable", "reason_code": "no_model_anywhere", "reason": "外包装与附签均明确无型号字段", "evidence": evidences, "trace_steps": [{"step": "R060 字段存在性检查", "result": "reject", "detail": "任一允许位置均无型号"}]}


def audit_unit(
    task: dict[str, Any],
    catalog: dict[str, RuleSOP],
    input_dir: Path,
    strategy: str = "v1_hybrid",
) -> dict[str, Any]:
    """执行单条商品审核，输出结论、分流状态、精确视觉证据与可解释推理链路。"""
    t0 = time.monotonic()
    key = f"{task['rule_id']}@{task['rule_version']}"
    rule = catalog[key]
    materials = _load_materials(task, input_dir)

    rid = task["rule_id"]
    if rid == "B001":
        res = _audit_b001(task, rule, materials, strategy)
    elif rid == "R005":
        res = _audit_r005(task, materials, strategy)
    elif rid == "R010":
        res = _audit_r010(task, materials, strategy)
    elif rid == "R014":
        res = _audit_r014(task, materials, strategy)
    elif rid == "R021":
        res = _audit_r021(task, materials, strategy)
    elif rid == "R026":
        res = _audit_r026(task, materials, strategy)
    elif rid == "R035":
        res = _audit_r035(task, rule, materials, strategy)
    elif rid == "R041":
        res = _audit_r041(task, materials, strategy)
    elif rid == "R048":
        res = _audit_r048(task, materials, strategy)
    elif rid == "R050":
        res = _audit_r050(task, materials, strategy)
    elif rid == "R060":
        res = _audit_r060(task, materials, strategy)
    else:
        res = {
            "label": "ambiguous",
            "applicability": "applicable",
            "reason_code": "unsupported_rule",
            "reason": f"规则 {key} 暂未接入自动化校验，转人工复核",
            "evidence": [],
            "trace_steps": [],
        }

    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
    routing = "auto_pass" if res["label"] == "pass" else "auto_reject" if res["label"] == "reject" else "human_review"

    return {
        "audit_unit_id": task["audit_unit_id"],
        "sample_id": task["sample_id"],
        "rule_id": task["rule_id"],
        "rule_version": task["rule_version"],
        "strategy": strategy,
        "execution_status": "completed",
        "label": res["label"],
        "applicability": res["applicability"],
        "routing": routing,
        "reason_code": res["reason_code"],
        "reason": res["reason"],
        "evidence": res["evidence"],
        "trace_steps": res["trace_steps"],
        "latency_ms": latency_ms,
    }


def annotate_targets(
    tasks: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    catalog: dict[str, RuleSOP],
    input_dir: Path,
) -> list[dict[str, Any]]:
    """对标注目标执行精确行/遮挡框定位（验证 IoU ≥ 0.5 与防胡猜不可读值）。"""
    by_id = {t["audit_unit_id"]: t for t in tasks}
    outputs: list[dict[str, Any]] = []

    for tgt in targets:
        task = by_id[tgt["audit_unit_id"]]
        verdict = audit_unit(task, catalog, input_dir, strategy="v1_hybrid")
        mat = next(m for m in task["materials"] if m["material_id"] == tgt["material_id"])
        analysis = analyze_image((input_dir / mat["relative_path"]).resolve())
        kvs = _extract_kv_lines(analysis)

        field_key = "材料编号" if "材料编号" in tgt["target"] else "型号"
        item = _find_field(kvs, (field_key,))
        if item is None:
            outputs.append(
                {
                    "annotation_id": tgt["annotation_id"],
                    "audit_unit_id": tgt["audit_unit_id"],
                    "material_id": tgt["material_id"],
                    "page_index": tgt["page_index"],
                    "value": None,
                    "status": "unreadable",
                    "label": verdict["label"],
                    "bbox": [0.1, 0.1, 0.9, 0.9],
                }
            )
            continue

        if item["occluded"] and not item["value"]:
            value, status = None, "unreadable"
        else:
            # 规范拼出完整行（保留字段名和原文内容，兼容 unicode_nfkc_strip）
            raw_line = nfkc_strip(item["line"].text)
            # 若 OCR 把中文全角冒号周围多加了空格，紧凑规整
            raw_line = re.sub(r"\s*:\s*", ":", raw_line)
            value = raw_line
            if field_key == "材料编号" and not is_valid_material_code(item["value"]):
                status = "invalid_value"
            else:
                status = "value"

        outputs.append(
            {
                "annotation_id": tgt["annotation_id"],
                "audit_unit_id": tgt["audit_unit_id"],
                "material_id": tgt["material_id"],
                "page_index": tgt["page_index"],
                "value": value,
                "status": status,
                "label": verdict["label"],
                "bbox": item["bbox"],
            }
        )
    return outputs
