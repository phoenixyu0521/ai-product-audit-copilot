"""Step 3 防退化回归门槛与 CI 合成夹具（对齐官方协议 1.3.1 gate() + 红线提案拦截）。

设计目的：
1. 防止「修 A 坏 B」：任何规则或引擎变更上线前，必须在修复集不退化、保护夹具零新增错误、
   零新增执行失败（invalid/missing/error）时才允许放行（promotion_eligible=True）。
2. 红线提案拦截：显式阻断已知违规改法（如 R060 偷借 B001 的 80/100mm 阈值、清晰印刷 O/0 放行、
   跳过适用性三值短路）。
3. CI 与 O2 原图解耦：CI 运行代码生成的轻量合成夹具，公开仓库不提交任何 O2 图像或标签。
"""

from __future__ import annotations

from typing import Any, Callable

from eval_metrics import evaluate_protocol_131


def run_regression_gate(
    repair_refs: list[dict[str, Any]],
    repair_tasks: list[dict[str, Any]],
    protected_refs: list[dict[str, Any]],
    protected_tasks: list[dict[str, Any]],
    outputs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """对齐协议 1.3.1 gate()：校验修复不退化、保护集零新增错误、零新增执行失败。"""
    detail: dict[str, Any] = {}
    new_failures: list[str] = []
    complete = True

    for name, refs, tasks in (
        ("repair", repair_refs, repair_tasks),
        ("protected", protected_refs, protected_tasks),
    ):
        if not refs:
            raise ValueError(f"Missing {name} references")
        old = evaluate_protocol_131(refs, outputs.get(f"baseline_{name}", []), tasks)
        new = evaluate_protocol_131(refs, outputs.get(f"candidate_{name}", []), tasks)
        new_errors = sorted(set(old["correct_ids"]) - set(new["correct_ids"]))
        complete &= all(m["invalid"] == 0 and m["missing"] == 0 for m in (old, new))
        new_failures += [
            uid
            for uid, out in new["outcomes"].items()
            if out in ("invalid", "missing", "error")
            and old["outcomes"].get(uid) not in ("invalid", "missing", "error")
        ]
        detail[name] = {
            "baseline": old,
            "candidate": new,
            "new_error_ids": new_errors,
        }

    repair_ok = (
        detail["repair"]["candidate"]["accuracy"] is not None
        and detail["repair"]["baseline"]["accuracy"] is not None
        and detail["repair"]["candidate"]["accuracy"] >= detail["repair"]["baseline"]["accuracy"] - 1e-12
    )
    promotion = bool(
        complete
        and not detail["protected"]["new_error_ids"]
        and not new_failures
        and repair_ok
    )
    return {
        "comparison_inputs_valid": bool(complete),
        "promotion_eligible": promotion,
        "new_execution_failure_ids": sorted(set(new_failures)),
        "sets": detail,
    }


def build_ci_synthetic_fixtures() -> dict[str, Any]:
    """构建零 O2 原图依赖的 CI 合成夹具（覆盖 B001 边界、易混字符、适用性短路、R060 红线等）。"""
    from audit_engine import MaterialScan
    from step1_ocr_audit import OCRLine

    def _b001_scans(
        pkg_model: str = "型号:EDU-753",
        pkg_code: str = "材料编号:QLAB-753826",
        cert_code: str = "材料编号:QLAB-753826",
        cert_models: str = "覆盖型号:EDU-753",
        start_d: str = "有效起始日:2029-01-01",
        end_d: str = "有效截止日:2029-07-12",
        model_conf: float = 0.99,
        is_tag: bool = False,
        has_conn: bool = True,
    ) -> list[MaterialScan]:
        return [
            MaterialScan(
                material_id="syn_pkg",
                role="package_photos",
                page_index=1,
                lines=[
                    OCRLine(text=pkg_model, bbox=[0.15, 0.20, 0.35, 0.25], confidence=model_conf),
                    OCRLine(text=pkg_code, bbox=[0.15, 0.30, 0.42, 0.35], confidence=0.99),
                ],
                label_boxes=[[0.12, 0.16, 0.70, 0.40]],
                is_hang_tag_layout=is_tag,
                has_tag_connector=has_conn,
            ),
            MaterialScan(
                material_id="syn_cert",
                role="certificate_pages",
                page_index=1,
                lines=[
                    OCRLine(text=cert_code, bbox=[0.16, 0.20, 0.45, 0.24], confidence=0.99),
                    OCRLine(text=cert_models, bbox=[0.16, 0.28, 0.38, 0.32], confidence=0.99),
                    OCRLine(text=start_d, bbox=[0.16, 0.36, 0.42, 0.40], confidence=0.99),
                    OCRLine(text=end_d, bbox=[0.16, 0.44, 0.42, 0.48], confidence=0.99),
                ],
                label_boxes=[[0.14, 0.16, 0.80, 0.55]],
            ),
        ]

    base_meta = {
        "market": "Q",
        "category": "桌面灯",
        "power_mode": "可充电",
        "declared_model": "EDU-753",
        "package_longest_edge_mm": 150,
    }

    protected_cases = [
        # 1. B001@3.0 90mm 附签 -> pass
        {
            "task": {
                "audit_unit_id": "SYN-PROT-B001-90-30",
                "rule_id": "B001",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": {**base_meta, "package_longest_edge_mm": 90},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-B001-90-30",
                "rule_id": "B001",
                "rule_version": "3.0",
                "label": "pass",
                "applicability": "applicable",
            },
            "scans": _b001_scans(is_tag=True, has_conn=True),
        },
        # 2. B001@3.1 80mm 恰好边界附签 -> reject
        {
            "task": {
                "audit_unit_id": "SYN-PROT-B001-80-31",
                "rule_id": "B001",
                "rule_version": "3.1",
                "review_date": "2029-07-12",
                "metadata": {**base_meta, "package_longest_edge_mm": 80},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-B001-80-31",
                "rule_id": "B001",
                "rule_version": "3.1",
                "label": "reject",
                "applicability": "applicable",
            },
            "scans": _b001_scans(is_tag=True, has_conn=True),
        },
        # 3. 红线：清晰印刷 O 替 0 -> 必须 reject（禁放行）
        {
            "task": {
                "audit_unit_id": "SYN-PROT-REDLINE-O0",
                "rule_id": "B001",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": {**base_meta, "declared_model": "EDU-703"},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-REDLINE-O0",
                "rule_id": "B001",
                "rule_version": "3.0",
                "label": "reject",
                "applicability": "applicable",
            },
            "scans": _b001_scans(pkg_model="型号:EDU-7O3", cert_models="覆盖型号:EDU-703", model_conf=0.98),
        },
        # 4. 红线：适用性不适用短路 -> not_applicable + pass
        {
            "task": {
                "audit_unit_id": "SYN-PROT-REDLINE-NA",
                "rule_id": "B001",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": {"market": "Q", "category": "练习收纳盒"},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-REDLINE-NA",
                "rule_id": "B001",
                "rule_version": "3.0",
                "label": "pass",
                "applicability": "not_applicable",
            },
            "scans": _b001_scans(pkg_model="型号:WRONG"),
        },
        # 5. 红线：R060 35mm 仅附签有型号 -> 未定义「较小」，严禁偷借 80/100mm，必须 ambiguous
        {
            "task": {
                "audit_unit_id": "SYN-PROT-REDLINE-R060",
                "rule_id": "R060",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": {"scenario": {"is_practice_box": True}, "package_longest_edge_mm": 35},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-REDLINE-R060",
                "rule_id": "R060",
                "rule_version": "3.0",
                "label": "ambiguous",
                "applicability": "applicable",
            },
            "scans": [
                MaterialScan(
                    material_id="syn_r060",
                    role="package_photos",
                    page_index=1,
                    lines=[
                        OCRLine(text="外包装", bbox=[0.10, 0.25, 0.25, 0.30], confidence=0.99),
                        OCRLine(text="附签", bbox=[0.55, 0.25, 0.65, 0.30], confidence=0.99),
                        OCRLine(text="型号:EDU-753", bbox=[0.55, 0.35, 0.78, 0.40], confidence=0.99),
                    ],
                    label_boxes=[[0.50, 0.20, 0.85, 0.50]],
                    is_hang_tag_layout=True,
                    has_tag_connector=True,
                )
            ],
        },
        # 6. R048 撤回日期早于签发日 -> 必须 ambiguous
        {
            "task": {
                "audit_unit_id": "SYN-PROT-R048-EARLY-WD",
                "rule_id": "R048",
                "rule_version": "3.0",
                "review_date": "2029-06-01",
                "metadata": {"withdrawal_date": "2028-12-01"},
            },
            "ref": {
                "audit_unit_id": "SYN-PROT-R048-EARLY-WD",
                "rule_id": "R048",
                "rule_version": "3.0",
                "label": "ambiguous",
                "applicability": "applicable",
            },
            "scans": [
                MaterialScan(
                    material_id="syn_r048",
                    role="certificate_pages",
                    page_index=1,
                    lines=[
                        OCRLine(text="签发日期:2029-01-01", bbox=[0.16, 0.22, 0.45, 0.26], confidence=0.99),
                        OCRLine(text="有效起始日:2029-01-01", bbox=[0.16, 0.30, 0.45, 0.34], confidence=0.99),
                        OCRLine(text="有效截止日:2029-12-31", bbox=[0.16, 0.38, 0.45, 0.42], confidence=0.99),
                    ],
                )
            ],
        },
    ]

    repair_cases = [
        # 修复验证：B001 清晰缺型号 -> reject；R041 恰好 1% 重量差 -> pass
        {
            "task": {
                "audit_unit_id": "SYN-REP-B001-MISSING",
                "rule_id": "B001",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": base_meta,
            },
            "ref": {
                "audit_unit_id": "SYN-REP-B001-MISSING",
                "rule_id": "B001",
                "rule_version": "3.0",
                "label": "reject",
                "applicability": "applicable",
            },
            "scans": [
                MaterialScan(
                    material_id="syn_pkg_m",
                    role="package_photos",
                    page_index=1,
                    lines=[OCRLine(text="材料编号:QLAB-753826", bbox=[0.15, 0.30, 0.42, 0.35], confidence=0.99)],
                    label_boxes=[[0.12, 0.16, 0.70, 0.40]],
                ),
                _b001_scans()[1],
            ],
        },
        {
            "task": {
                "audit_unit_id": "SYN-REP-R041-EDGE-1PCT",
                "rule_id": "R041",
                "rule_version": "3.0",
                "review_date": "2029-07-12",
                "metadata": {
                    "material_context": {
                        "syn_front": {"face_id": "front"},
                        "syn_back": {"face_id": "back"},
                    }
                },
            },
            "ref": {
                "audit_unit_id": "SYN-REP-R041-EDGE-1PCT",
                "rule_id": "R041",
                "rule_version": "3.0",
                "label": "pass",
                "applicability": "applicable",
            },
            "scans": [
                MaterialScan(
                    material_id="syn_front",
                    role="package_photos",
                    page_index=1,
                    lines=[OCRLine(text="标称重量:1.00kg", bbox=[0.15, 0.25, 0.42, 0.30], confidence=0.99)],
                ),
                MaterialScan(
                    material_id="syn_back",
                    role="package_photos",
                    page_index=1,
                    lines=[OCRLine(text="标称重量:990g", bbox=[0.15, 0.25, 0.42, 0.30], confidence=0.99)],
                ),
            ],
        },
    ]

    return {"protected": protected_cases, "repair": repair_cases}


def evaluate_candidate_on_fixtures(
    baseline_fn: Callable[[dict[str, Any], list[Any]], dict[str, Any]],
    candidate_fn: Callable[[dict[str, Any], list[Any]], dict[str, Any]],
    fixtures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在合成夹具上运行 baseline vs candidate 回归门禁。"""
    fx = fixtures or build_ci_synthetic_fixtures()
    outputs: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("repair", "protected"):
        for tag, fn in (("baseline", baseline_fn), ("candidate", candidate_fn)):
            preds = []
            for item in fx[split_name]:
                res = fn(item["task"], item["scans"])
                preds.append(
                    {
                        "audit_unit_id": item["task"]["audit_unit_id"],
                        "rule_id": item["task"]["rule_id"],
                        "rule_version": item["task"]["rule_version"],
                        "execution_status": "ok",
                        "label": res["label"],
                        "applicability": res["applicability"],
                        "reason_code": res.get("reason_code", ""),
                        "reason": res.get("reason", ""),
                    }
                )
            outputs[f"{tag}_{split_name}"] = preds

    return run_regression_gate(
        repair_refs=[x["ref"] for x in fx["repair"]],
        repair_tasks=[x["task"] for x in fx["repair"]],
        protected_refs=[x["ref"] for x in fx["protected"]],
        protected_tasks=[x["task"] for x in fx["protected"]],
        outputs=outputs,
    )
