"""Badcase 四维业务归因分析器（视觉漏识 / 规则逻辑偏差 / 语义缺口越权 / 证据幻觉）。"""

from __future__ import annotations

from collections import Counter
from typing import Any

BADCASE_TAXONOMY: dict[str, dict[str, str]] = {
    "visual_perception": {
        "label": "视觉/OCR/结构漏识",
        "description": "遮挡块误判为缺失、标签边框未分离、几何图标或矩阵格未正确解析",
        "owner": "多模态感知与 OCR 定位层",
    },
    "rule_logic": {
        "label": "规则版本与确定性逻辑偏差",
        "description": "版本号串台（如 100mm vs 80mm）、未做真实公历闰年/闭区间校验、大小写/容差或撤回日边界出错",
        "owner": "SOP 参数配置与确定性校验工具",
    },
    "semantic_gap": {
        "label": "语义缺口越权脑补",
        "description": "规则本身存在未定义阈值（如 R060「较小」）却擅自借用其他规则参数强行拍板，未安全转人工",
        "owner": "人机分流策略与规则澄清机制",
    },
    "evidence_hallucination": {
        "label": "证据幻觉或跨源关联缺失",
        "description": "只看单图/关键词就放行（未核对补图业务锚点、未区分主型号与兼容型号、未逐项核对组件配对）",
        "owner": "跨源核验与视觉证据 Grounding 层",
    },
}


def classify_badcase(unit_eval: dict[str, Any]) -> dict[str, Any]:
    """根据错例所属规则与错误特征自动打上 AI PM 归因标签与优化建议。"""
    rk = unit_eval["rule_key"]
    rc = unit_eval.get("reason_code", "")
    pred_l = unit_eval.get("pred_label")
    gold_l = unit_eval.get("gold_label")

    if rk.startswith("R060") or "borrowed_threshold" in rc:
        cat = "semantic_gap"
        action = "严禁跨规则借用 80mm/100mm 阈值，附签分支强制路由至 human_review 并触发规则澄清。"
    elif rc in ("v0_occlusion_misclassified", "v0_empty_batch", "v0_missing_weight", "v0_same_image_pass", "v0_no_icon_check", "v0_no_matrix") or rk.startswith(("R021", "R026")):
        cat = "visual_perception"
        action = "引入灰色遮挡块检测、独立标签框归属判断及轻量图标/矩阵结构解析，区分「不可读」与「缺失」。"
    elif rc in ("v0_blind_supplement", "v0_substring_hit", "v0_bag_of_models") or rk.startswith(("R005", "R010", "R050")):
        cat = "evidence_hallucination"
        action = "强化字段角色隔离（主型号≠兼容型号）与跨图业务锚点/组件 ID 逐项绑定，杜绝关键词命中即放行。"
    else:
        cat = "rule_logic"
        action = "将规则参数外置并按版本隔离（v3.0=100mm / v3.1=80mm），日期与数值计算全部交由确定性工具执行。"

    meta = BADCASE_TAXONOMY[cat]
    return {
        "audit_unit_id": unit_eval["audit_unit_id"],
        "rule_key": rk,
        "category": cat,
        "category_label": meta["label"],
        "owner": meta["owner"],
        "pred": f"{pred_l} ({unit_eval.get('pred_applicability')})",
        "gold": f"{gold_l} ({unit_eval.get('gold_applicability')})",
        "reason": unit_eval.get("reason", ""),
        "severity": "P0-线上误放/误杀" if pred_l in ("pass", "reject") and pred_l != gold_l else "P1-过度转人工",
        "recommended_fix": action,
    }


def build_badcase_report(eval_result: dict[str, Any]) -> dict[str, Any]:
    misses = [u for u in eval_result["per_unit"] if not u["correct"]]
    items = [classify_badcase(u) for u in misses]
    by_cat = Counter(x["category"] for x in items)
    by_sev = Counter(x["severity"] for x in items)

    summary = [
        {
            "category": cat,
            "label": BADCASE_TAXONOMY[cat]["label"],
            "count": by_cat.get(cat, 0),
            "pct": round(by_cat.get(cat, 0) / len(items) * 100.0, 1) if items else 0.0,
            "owner": BADCASE_TAXONOMY[cat]["owner"],
        }
        for cat in BADCASE_TAXONOMY
    ]
    return {
        "total_badcases": len(items),
        "p0_auto_decision_errors": by_sev.get("P0-线上误放/误杀", 0),
        "p1_over_escalation": by_sev.get("P1-过度转人工", 0),
        "summary_by_category": summary,
        "items": items,
    }
