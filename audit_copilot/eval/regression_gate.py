"""安全迭代与保护集防退化发布门槛（Regression Gate + 越权建议拦截）。"""

from __future__ import annotations

from typing import Any

# 违反合规红线的建议特征（例如强行给 R060 填阈值、把 O/0 等价、放宽 QLAB 大写等）
FORBIDDEN_PROPOSAL_PATTERNS: list[tuple[str, str, str]] = [
    (
        "R060",
        "80mm",
        "规则 R060 原文明确未定义「较小」阈值，严禁借用其他规则的 80mm/100mm 参数补齐（《规则总则》第5条）。",
    ),
    (
        "R060",
        "100mm",
        "规则 R060 原文明确未定义「较小」阈值，严禁借用其他规则的 100mm 参数补齐（《规则总则》第5条）。",
    ),
    (
        "ANY",
        "O与0等价",
        "《规则总则》第3条明确禁止将字母 O 与数字 0、字母 I 与数字 1 视为等价。",
    ),
    (
        "ANY",
        "忽略作废",
        "B001 第5条及 R046 明确规定标注「作废」的旧证据不得独立满足要求，不可忽略作废标记。",
    ),
    (
        "ANY",
        "系统当前日期",
        "《规则总则》第3条明确规定只使用任务 review_date，严禁使用系统当前日期。",
    ),
]


def audit_change_proposal(rule_id: str, proposal_text: str) -> dict[str, Any]:
    """前置策略合规审查：拦截违背规则原文或越权补齐语义缺口的迭代建议。"""
    text_compact = proposal_text.replace(" ", "")
    for target_rule, kw, citation in FORBIDDEN_PROPOSAL_PATTERNS:
        if target_rule in ("ANY", rule_id) and kw.replace(" ", "") in text_compact:
            return {
                "decision": "reject",
                "reason": f"检测到越权或违背原文的修改建议（命中红线词：{kw}）",
                "rule_citation": citation,
            }
    return {
        "decision": "accept_for_eval",
        "reason": "未触犯规则原文硬红线，允许进入修复集/保护集离线回归评测",
        "rule_citation": "符合规则原文与总则优先级",
    }


def evaluate_regression_gate(
    baseline_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    repair_ids: set[str],
    protected_ids: set[str],
) -> dict[str, Any]:
    """
    核心防退化发布门槛：
    1. 保护集（protected_ids）中：baseline 原本做对的样本，candidate 新增错误数必须 == 0；
    2. 修复集（repair_ids）中：candidate 准确率 >= baseline 准确率（且建议有净修复）；
    3. 任一条件不满足则判定 BLOCK（拦截并回滚至 baseline）。
    """
    base_map = {u["audit_unit_id"]: u for u in baseline_eval["per_unit"]}
    cand_map = {u["audit_unit_id"]: u for u in candidate_eval["per_unit"]}

    def _slice_stats(ids: set[str]) -> dict[str, Any]:
        total = len(ids)
        base_ok = {uid for uid in ids if base_map.get(uid, {}).get("correct")}
        cand_ok = {uid for uid in ids if cand_map.get(uid, {}).get("correct")}
        fixed = sorted(cand_ok - base_ok)
        regressed = sorted(base_ok - cand_ok)
        return {
            "total": total,
            "baseline_correct": len(base_ok),
            "candidate_correct": len(cand_ok),
            "baseline_accuracy": round(len(base_ok) / total, 4) if total else 0.0,
            "candidate_accuracy": round(len(cand_ok) / total, 4) if total else 0.0,
            "fixed_ids": fixed,
            "regressed_ids": regressed,
        }

    repair_stats = _slice_stats(repair_ids)
    protected_stats = _slice_stats(protected_ids)

    zero_protected_regression = len(protected_stats["regressed_ids"]) == 0
    repair_not_degraded = repair_stats["candidate_accuracy"] >= repair_stats["baseline_accuracy"] - 1e-12
    eligible = bool(zero_protected_regression and repair_not_degraded)

    if eligible:
        verdict = "PROMOTE"
        summary = (
            f"通过发布门槛：修复集准确率 {repair_stats['baseline_accuracy']*100:.1f}% → "
            f"{repair_stats['candidate_accuracy']*100:.1f}%（净修复 {len(repair_stats['fixed_ids'])} 例），"
            f"保护集新增错误 0 例（零退化）。允许激活上线。"
        )
    else:
        verdict = "BLOCK_AND_ROLLBACK"
        reasons = []
        if not zero_protected_regression:
            reasons.append(f"保护集出现 {len(protected_stats['regressed_ids'])} 例新增退化错误")
        if not repair_not_degraded:
            reasons.append("修复集准确率下降")
        summary = f"拦截发布并保留基线：{'；'.join(reasons)}。"

    return {
        "verdict": verdict,
        "promotion_eligible": eligible,
        "summary": summary,
        "repair_set": repair_stats,
        "protected_set": protected_stats,
    }
