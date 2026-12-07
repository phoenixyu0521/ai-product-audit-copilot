"""业务核心指标（A / M 机审率 / U 机审准确率 / Q 综合质量）与千单成本 ROI 模型。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from audit_copilot.audit.verifier import nfkc_strip


def bbox_iou(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_predictions(
    tasks: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    golds: list[dict[str, Any]],
    human_cost_per_unit: float = 0.45,
    ai_cost_per_unit: float = 0.008,
    override_latency_ms: float | None = None,
) -> dict[str, Any]:
    """按协议 1.3.1 联合正确口径计算 A/M/U/Q，并输出分规则族指标与千单商业 ROI。"""
    gold_by_id = {g["audit_unit_id"]: g for g in golds}
    task_by_id = {t["audit_unit_id"]: t for t in tasks}
    pred_by_id = {p["audit_unit_id"]: p for p in predictions}

    total = len(golds)
    correct = 0
    label_only_correct = 0
    app_correct = 0
    binary_pred_count = 0
    binary_pred_correct = 0
    binary_truth_count = sum(1 for g in golds if g["label"] in ("pass", "reject"))
    binary_truth_correct = 0
    evidence_valid_count = 0

    routing_dist = {"auto_pass": 0, "auto_reject": 0, "human_review": 0}
    by_rule: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "auto": 0})
    latencies: list[float] = []
    per_unit: list[dict[str, Any]] = []

    for uid, g in gold_by_id.items():
        p = pred_by_id.get(uid)
        t = task_by_id[uid]
        rkey = f"{g['rule_id']}@{g['rule_version']}"
        by_rule[rkey]["total"] += 1

        if p is None:
            per_unit.append({"audit_unit_id": uid, "rule_key": rkey, "correct": False, "pred": None, "gold": g})
            continue

        latencies.append(float(p.get("latency_ms", 0.0)))
        lbl_ok = p["label"] == g["label"]
        app_ok = p["applicability"] == g["applicability"]
        joint_ok = lbl_ok and app_ok

        label_only_correct += int(lbl_ok)
        app_correct += int(app_ok)
        correct += int(joint_ok)

        routing = p.get("routing") or (
            "auto_pass" if p["label"] == "pass" else "auto_reject" if p["label"] == "reject" else "human_review"
        )
        routing_dist[routing] = routing_dist.get(routing, 0) + 1

        if p["label"] in ("pass", "reject"):
            binary_pred_count += 1
            by_rule[rkey]["auto"] += 1
            if joint_ok:
                binary_pred_correct += 1
        if joint_ok and g["label"] in ("pass", "reject"):
            binary_truth_correct += 1
        if joint_ok:
            by_rule[rkey]["correct"] += 1

        # 校验证据引用材料合法性
        valid_pages = {(m["material_id"], m["page_index"]) for m in t["materials"]}
        evs = p.get("evidence", [])
        ev_ok = all((e.get("material_id"), e.get("page_index")) in valid_pages for e in evs)
        if ev_ok:
            evidence_valid_count += 1

        per_unit.append(
            {
                "audit_unit_id": uid,
                "rule_key": rkey,
                "correct": joint_ok,
                "label_ok": lbl_ok,
                "app_ok": app_ok,
                "pred_label": p["label"],
                "pred_applicability": p["applicability"],
                "gold_label": g["label"],
                "gold_applicability": g["applicability"],
                "reason_code": p.get("reason_code", ""),
                "reason": p.get("reason", ""),
                "routing": routing,
            }
        )

    accuracy = correct / total if total else 0.0
    machine_review_rate = binary_pred_count / total if total else 0.0
    machine_precision = binary_pred_correct / binary_pred_count if binary_pred_count else None
    decisive_coverage_u = binary_truth_correct / binary_truth_count if binary_truth_count else accuracy
    quality_q = 0.7 * accuracy + 0.3 * decisive_coverage_u

    # 商业 ROI 测算（按 1,000 单基准）
    human_review_ratio = 1.0 - machine_review_rate
    pure_human_per_1k = round(1000.0 * human_cost_per_unit, 2)
    ai_hitl_per_1k = round(1000.0 * (ai_cost_per_unit + human_review_ratio * human_cost_per_unit), 2)
    cost_saving_per_1k = round(pure_human_per_1k - ai_hitl_per_1k, 2)
    cost_saving_pct = round((cost_saving_per_1k / pure_human_per_1k) * 100.0, 1) if pure_human_per_1k else 0.0

    # 误放/误杀风险（自动放行或自动驳回中的出错比例）
    auto_error_count = binary_pred_count - binary_pred_correct
    auto_error_rate = auto_error_count / binary_pred_count if binary_pred_count else 0.0

    avg_latency = override_latency_ms if override_latency_ms is not None else (
        round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    )

    rule_breakdown = [
        {
            "rule_key": rk,
            "total": st["total"],
            "correct": st["correct"],
            "accuracy": round(st["correct"] / st["total"], 4) if st["total"] else 0.0,
            "machine_review_rate": round(st["auto"] / st["total"], 4) if st["total"] else 0.0,
        }
        for rk, st in sorted(by_rule.items())
    ]

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "label_only_accuracy": round(label_only_correct / total, 4) if total else 0.0,
        "applicability_accuracy": round(app_correct / total, 4) if total else 0.0,
        "machine_review_rate": round(machine_review_rate, 4),
        "machine_precision": round(machine_precision, 4) if machine_precision is not None else None,
        "decisive_coverage_u": round(decisive_coverage_u, 4),
        "quality_q": round(quality_q, 4),
        "auto_error_count": auto_error_count,
        "auto_error_rate": round(auto_error_rate, 4),
        "evidence_ref_valid_rate": round(evidence_valid_count / total, 4) if total else 0.0,
        "avg_latency_ms": avg_latency,
        "routing_distribution": routing_dist,
        "roi_per_1k_units": {
            "human_cost_per_unit_cny": human_cost_per_unit,
            "ai_cost_per_unit_cny": ai_cost_per_unit,
            "pure_human_cny": pure_human_per_1k,
            "ai_hitl_cny": ai_hitl_per_1k,
            "saving_cny": cost_saving_per_1k,
            "saving_pct": cost_saving_pct,
            "human_workload_reduced_pct": round(machine_review_rate * 100.0, 1),
        },
        "rule_breakdown": rule_breakdown,
        "per_unit": per_unit,
    }


def evaluate_annotations(preds: list[dict[str, Any]], golds: list[dict[str, Any]]) -> dict[str, Any]:
    pred_by_id = {p["annotation_id"]: p for p in preds}
    details: list[dict[str, Any]] = []
    passed = 0
    for g in golds:
        aid = g["annotation_id"]
        p = pred_by_id.get(aid)
        if not p:
            details.append({"annotation_id": aid, "passed": False, "iou": 0.0, "reason": "missing"})
            continue
        iou_val = round(bbox_iou(p["bbox"], g["expected_bbox"]), 4)
        exp_v, got_v = g["expected_value"], p["value"]
        if exp_v is None:
            val_ok = got_v is None
        else:
            val_ok = isinstance(got_v, str) and nfkc_strip(got_v) == nfkc_strip(exp_v)
        st_ok = p["status"] == g["expected_status"]
        lbl_ok = p["label"] == g["expected_label"]
        iou_ok = iou_val >= float(g.get("bbox_iou_min", 0.5))
        ok = val_ok and st_ok and lbl_ok and iou_ok
        passed += int(ok)
        details.append(
            {
                "annotation_id": aid,
                "passed": bool(ok),
                "iou": float(iou_val),
                "value_ok": bool(val_ok),
                "status_ok": bool(st_ok),
                "label_ok": bool(lbl_ok),
                "pred_value": got_v,
                "expected_value": exp_v,
                "pred_status": p["status"],
                "expected_status": g["expected_status"],
            }
        )
    return {
        "total": len(golds),
        "passed": passed,
        "pass_rate": round(passed / len(golds), 4) if golds else 0.0,
        "details": details,
    }
