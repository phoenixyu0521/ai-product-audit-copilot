"""规则版本差异分析（如 B001 v3.0 100mm vs v3.1 80mm 灰度影响分析）。"""

from __future__ import annotations

from typing import Any

from audit_copilot.rules.catalog import RuleSOP


def diff_rule_versions(old_rule: RuleSOP, new_rule: RuleSOP) -> dict[str, Any]:
    """比较同一规则的两个版本，定位外置参数变化与未受影响能力。"""
    param_changes: list[dict[str, Any]] = []
    unchanged_params: list[str] = []

    all_keys = sorted(set(old_rule.parameters.keys()) | set(new_rule.parameters.keys()))
    for k in all_keys:
        v_old = old_rule.parameters.get(k)
        v_new = new_rule.parameters.get(k)
        if v_old != v_new:
            param_changes.append({"parameter": k, "old_value": v_old, "new_value": v_new})
        else:
            unchanged_params.append(k)

    impact_summary = "无结构化参数变化"
    if any(c["parameter"] == "small_package_threshold_mm" for c in param_changes):
        c = next(c for c in param_changes if c["parameter"] == "small_package_threshold_mm")
        impact_summary = (
            f"小包装附签豁免阈值从 {c['old_value']}mm 收紧至 {c['new_value']}mm："
            f"包装最长边在 [{c['new_value']}mm, {c['old_value']}mm) 区间内且使用附签的商品将由通过变为驳回；"
            f"其余适用性、型号归一、编号格式、证明日期和冲突优先逻辑均保持不变并复用。"
        )

    return {
        "rule_id": old_rule.rule_id,
        "old_version": old_rule.version,
        "new_version": new_rule.version,
        "old_source_sha256": old_rule.source_sha256,
        "new_source_sha256": new_rule.source_sha256,
        "parameter_changes": param_changes,
        "unchanged_parameters": unchanged_params,
        "reused_capabilities": [
            "适用性三值短路判断",
            "型号 NFKC 归一化与 O/0 I/1 严格区分",
            "材料编号 QLAB-6位数字格式核验",
            "证明文件公历闭区间有效期核验",
            "有效材料冲突优先转人工逻辑",
        ],
        "impact_summary": impact_summary,
    }
