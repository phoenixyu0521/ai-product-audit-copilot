"""Step 3 评测指标、95% Wilson 置信区间、4 类 Badcase 归因、全口径 ROI 模型与 IoU 冒烟验证。

协议来源与口径声明：
- 核心指标公式严格对齐 O2 学生包 `02_协议与评分/校验工具/quality.py` 与 `03_公开开发集/metric_reference.py`
  （执行协议 protocol_version = 1.3.1；赛事教学包未附开源再分发许可，本文件为按协议独立实现，不含官方代码或数据）。
- 本数据集为 64 条公开合成教学单元（作者指定参考标签），所有比例指标统一称为「相对参考标签的一致率」，
  严禁称为「真实业务准确率」或「合规正确率」。
- 人工改判仅记入独立运营台账，绝不回填计入 A、U、Q 或 machine_accuracy。
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from typing import Any

LABELS = ("pass", "reject", "ambiguous")
APPLICABILITY = ("applicable", "not_applicable", "unknown")
Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> dict[str, Any] | None:
    """计算二项比例的 95% Wilson 置信区间（小样本下比正态近似更稳健）。"""
    if n <= 0:
        return None
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "k": k,
        "n": n,
        "rate": round(p, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "half_width": round((high - low) / 2.0, 4),
    }


def _validate_prediction(pred: dict[str, Any], task: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if pred.get("audit_unit_id") != task["audit_unit_id"]:
        errs.append("unit_id_mismatch")
    if pred.get("rule_id") != task["rule_id"] or str(pred.get("rule_version")) != str(task["rule_version"]):
        errs.append("rule_version_mismatch")
    status = pred.get("execution_status", "ok")
    if status not in ("ok", "error"):
        errs.append("invalid_execution_status")
    if status == "ok":
        if pred.get("label") not in LABELS:
            errs.append("invalid_label")
        if pred.get("applicability") not in APPLICABILITY:
            errs.append("invalid_applicability")
    return errs


def evaluate_protocol_131(
    refs: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """按协议 1.3.1 计算分离指标，并逐项附带样本量与 95% Wilson 置信区间。"""
    task_by_id = {t["audit_unit_id"]: t for t in tasks}
    ref_by_id = {r["audit_unit_id"]: r for r in refs}

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    extraneous = 0
    unidentified = 0
    for p in preds:
        uid = p.get("audit_unit_id") if isinstance(p, dict) else None
        if not isinstance(uid, str) or not uid:
            unidentified += 1
            continue
        if uid not in ref_by_id:
            extraneous += 1
            continue
        grouped[uid].append(p)

    c: dict[str, Any] = {
        "all": len(refs),
        "correct": 0,
        "label_only_correct": 0,
        "applicability_correct": 0,
        "binary_correct": 0,
        "binary_truth": sum(1 for r in refs if r["label"] in ("pass", "reject")),
        "pass": 0,
        "reject": 0,
        "ambiguous": 0,
        "error": 0,
        "invalid": 0,
        "missing": 0,
        "extraneous": extraneous,
        "unidentified_invalid_records": unidentified,
    }
    outcomes: dict[str, str] = {}
    correct_ids: list[str] = []
    issues: dict[str, list[str]] = {}
    confusion = {truth: {x: 0 for x in LABELS + ("error", "invalid", "missing")} for truth in LABELS}
    truth_counts = Counter(r["label"] for r in refs)

    for uid, r in ref_by_id.items():
        rows = grouped[uid]
        errs: list[str] = []
        if not rows:
            out = "missing"
        elif len(rows) > 1:
            out = "invalid"
            errs = ["duplicate_output"]
        else:
            errs = _validate_prediction(rows[0], task_by_id[uid])
            if errs:
                out = "invalid"
            elif rows[0].get("execution_status", "ok") == "error":
                out = "error"
            else:
                out = rows[0]["label"]

        outcomes[uid] = out
        c[out] += 1
        confusion[r["label"]][out] += 1
        if errs:
            issues[uid] = errs
        if out in LABELS:
            label_ok = out == r["label"]
            app_ok = rows[0]["applicability"] == r["applicability"]
            c["label_only_correct"] += int(label_ok)
            c["applicability_correct"] += int(app_ok)
            if label_ok and app_ok:
                c["correct"] += 1
                correct_ids.append(uid)
                if out in ("pass", "reject"):
                    c["binary_correct"] += 1

    n = c["all"]
    count_binary = c["pass"] + c["reject"]
    a = c["correct"] / n if n else None
    u = c["binary_correct"] / c["binary_truth"] if c["binary_truth"] else a
    m = count_binary / n if n else None
    mach_acc = c["binary_correct"] / count_binary if count_binary else None
    q = 0.7 * a + 0.3 * u if (a is not None and u is not None) else None

    c.update(
        accuracy=round(a, 6) if a is not None else None,
        label_only_accuracy=round(c["label_only_correct"] / n, 6) if n else None,
        applicability_accuracy=round(c["applicability_correct"] / n, 6) if n else None,
        machine_review_rate=round(m, 6) if m is not None else None,
        machine_accuracy=round(mach_acc, 6) if mach_acc is not None else None,
        correct_decisive_coverage=round(u, 6) if u is not None else None,
        quality=round(q, 6) if q is not None else None,
        correct_ids=sorted(correct_ids),
        outcomes=outcomes,
        issues=issues,
        label_confusion_matrix=confusion,
        truth_label_counts=dict(sorted(truth_counts.items())),
        protocol_version="1.3.1",
        wilson_95_ci={
            "accuracy": wilson_ci(c["correct"], n),
            "machine_review_rate": wilson_ci(count_binary, n),
            "machine_accuracy": wilson_ci(c["binary_correct"], count_binary),
            "correct_decisive_coverage": wilson_ci(c["binary_correct"], c["binary_truth"]),
            "label_only_accuracy": wilson_ci(c["label_only_correct"], n),
            "applicability_accuracy": wilson_ci(c["applicability_correct"], n),
            "quality_note": "Q = 0.7*A + 0.3*U 为复合加权指标，不直接套用二项比例 Wilson 区间",
        },
    )
    return c


def classify_badcases(
    refs: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """将所有判错样本归入 4 类根因，支撑定向迭代与产品复盘。"""
    metrics = evaluate_protocol_131(refs, preds, tasks)
    correct_set = set(metrics["correct_ids"])
    pred_by_id = {p["audit_unit_id"]: p for p in preds if isinstance(p, dict) and p.get("audit_unit_id")}

    categories: dict[str, list[dict[str, Any]]] = {
        "applicability_contract": [],
        "perception_ocr": [],
        "conflict_ambiguous_routing": [],
        "rule_boundary_logic": [],
    }

    for r in refs:
        uid = r["audit_unit_id"]
        if uid in correct_set:
            continue
        p = pred_by_id.get(uid, {})
        reason_code = str(p.get("reason_code", ""))
        p_label = p.get("label", "missing")
        p_app = p.get("applicability", "missing")

        if p_app != r["applicability"]:
            cat = "applicability_contract"
        elif any(k in reason_code for k in ("occlud", "ocr", "empty_value", "unreadable", "missing_")):
            cat = "perception_ocr"
        elif r["label"] == "ambiguous" or p_label == "ambiguous":
            cat = "conflict_ambiguous_routing"
        else:
            cat = "rule_boundary_logic"

        categories[cat].append(
            {
                "audit_unit_id": uid,
                "rule_id": r["rule_id"],
                "rule_version": r["rule_version"],
                "ref_label": r["label"],
                "ref_applicability": r["applicability"],
                "pred_label": p_label,
                "pred_applicability": p_app,
                "pred_reason_code": reason_code,
                "pred_reason": p.get("reason", ""),
            }
        )

    return {
        "total_badcases": sum(len(v) for v in categories.values()),
        "counts": {k: len(v) for k, v in categories.items()},
        "details": categories,
    }


def compute_roi_sensitivity(
    human_unit_costs: list[float] | None = None,
    scenario_machine_rates: list[float] | None = None,
    qa_sample_rate: float = 0.05,
    machine_error_rate: float = 0.02,
    rework_cost_multiplier: float = 3.0,
    cpu_cost_per_unit: float = 0.002,
    vlm_trigger_rate: float = 0.15,
    vlm_cost_per_call: float = 0.015,
    monthly_fixed_cost_cny: float = 1500.0,
    pricing_date: str = "2026-12-12",
) -> dict[str, Any]:
    """全口径 ROI 二维情景敏感性模型（区分变动成本与固定成本，明确标为情景假设而非预测值）。

    变动成本公式（每单，人民币）：
      C_sys = C_cpu + r_vlm * C_vlm + (1 - M) * C_review + r_qa * M * C_qa + e_err * M * C_rework
      其中假设 C_review = C_human（转人工复核按原人工单价计），C_qa = C_human，C_rework = rework_cost_multiplier * C_human。
    固定成本（独立列示，不混入单件变动成本）：服务器/存储运维 + 规则配置与回归维护月均成本。
    """
    costs = human_unit_costs or [0.30, 0.45, 0.60, 0.80]
    rates = scenario_machine_rates or [0.60, 0.70, 0.80, 0.90]

    def _build_mode(mode_name: str, eff_vlm_rate: float) -> dict[str, Any]:
        rows = []
        for c_h in costs:
            cells = []
            for m in rates:
                c_ai = cpu_cost_per_unit + eff_vlm_rate * vlm_cost_per_call
                c_review = (1.0 - m) * c_h
                c_qa = qa_sample_rate * m * c_h
                c_rework = machine_error_rate * m * (rework_cost_multiplier * c_h)
                c_sys = c_ai + c_review + c_qa + c_rework
                net_saving = c_h - c_sys
                net_saving_pct = net_saving / c_h if c_h > 0 else 0.0
                breakeven_monthly = math.ceil(monthly_fixed_cost_cny / net_saving) if net_saving > 0 else None
                cells.append(
                    {
                        "scenario_machine_rate": m,
                        "variable_cost_per_unit_cny": round(c_sys, 4),
                        "net_saving_per_unit_cny": round(net_saving, 4),
                        "net_variable_saving_pct": round(net_saving_pct, 4),
                        "breakeven_monthly_units": breakeven_monthly,
                    }
                )
            rows.append({"human_unit_cost_cny": c_h, "scenarios": cells})
        return {"mode": mode_name, "vlm_trigger_rate": eff_vlm_rate, "matrix": rows}

    return {
        "pricing_date": pricing_date,
        "disclaimer": "机审率 60%-90% 与人工单价 ¥0.30-0.80/单 均为情景假设（Scenario Assumptions），不代表真实业务预测值。",
        "assumptions": {
            "human_cost_basis": "按审核岗综合人力时薪 ¥25–45/小时 ÷ 每小时处理 50–85 单（理论区间约 ¥0.29–¥0.90/单，情景矩阵取整截断为 ¥0.30–¥0.80/单档位）",
            "cpu_cost_per_unit_cny": cpu_cost_per_unit,
            "vlm_cost_per_call_cny": vlm_cost_per_call,
            "vlm_cost_basis": "主流视觉模型单次图文调用（~1.5k 输入 + 200 输出 token）公开 API 估算价",
            "qa_sample_rate": qa_sample_rate,
            "machine_error_rate_assumption": machine_error_rate,
            "rework_cost_multiplier": rework_cost_multiplier,
            "monthly_fixed_cost_cny": monthly_fixed_cost_cny,
            "fixed_cost_basis": "本地/轻量云主机+存储运维+规则维护月均固定成本（独立列示，用于测算盈亏平衡月单量）",
        },
        "modes": {
            "local_ocr_rule_only": _build_mode("纯本地 OCR+规则引擎（零外部 API 费用）", 0.0),
            "ocr_rule_plus_vlm_fallback": _build_mode("本地 OCR+规则 + 可选 VLM 模糊件兜底", vlm_trigger_rate),
        },
    }


def iou_xyxy(a: list[float], b: list[float]) -> float:
    """计算两个归一化 [x1, y1, x2, y2] 框的交并比 IoU。"""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return round(inter / union, 4) if union > 0 else 0.0


def evaluate_iou_smoke(refs: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    """视觉定位 IoU 冒烟验证（Smoke Test, n=3；样本量极小，严禁称为正式评测）。"""
    pred_by_id = {p["annotation_id"]: p for p in preds}
    details = []
    passed = 0
    for r in refs:
        aid = r["annotation_id"]
        p = pred_by_id.get(aid)
        if not p:
            details.append({"annotation_id": aid, "passed": False, "iou": 0.0, "reason": "missing"})
            continue
        box_iou = iou_xyxy(p["bbox"], r["expected_bbox"])
        exp_val = r.get("expected_value")
        got_val = p.get("value")
        if exp_val is None:
            val_ok = got_val is None
        elif got_val is None:
            val_ok = False
        else:
            val_ok = unicodedata.normalize("NFKC", str(got_val)).strip() == unicodedata.normalize(
                "NFKC", str(exp_val)
            ).strip()
        status_ok = p.get("status") == r.get("expected_status")
        label_ok = p.get("label") == r.get("expected_label")
        iou_ok = box_iou >= float(r.get("bbox_iou_min", 0.5))
        ok = bool(val_ok and status_ok and label_ok and iou_ok)
        if ok:
            passed += 1
        details.append(
            {
                "annotation_id": aid,
                "passed": ok,
                "iou": box_iou,
                "iou_min": float(r.get("bbox_iou_min", 0.5)),
                "value_ok": val_ok,
                "status_ok": status_ok,
                "label_ok": label_ok,
            }
        )
    return {
        "test_type": "smoke_test_only_not_benchmark",
        "n": len(refs),
        "passed": passed,
        "pass_rate": round(passed / len(refs), 4) if refs else None,
        "details": details,
    }
