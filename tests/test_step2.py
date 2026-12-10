"""Step 2 自动化验收测试：验证规则外置、v3.0/v3.1 版本隔离、四项技术契约与裁决优先级。"""

from __future__ import annotations

from pathlib import Path

import pytest

from audit_engine import (
    MaterialScan,
    audit_b001,
    diff_rule_versions,
    load_rules_config,
    run_unit_from_dataset,
)
from step1_ocr_audit import OCRLine

DEV_INPUTS = Path("data/o2_public/03_公开开发集/inputs/audit_inputs.jsonl")


def _make_standard_scans(
    pkg_model: str = "型号:EDU-753",
    pkg_code: str = "材料编号:QLAB-753826",
    cert_code: str = "材料编号:QLAB-753826",
    cert_models: str = "覆盖型号:EDU-753",
    start_date: str = "有效起始日:2029-01-01",
    end_date: str = "有效截止日:2029-07-12",
    is_hang_tag: bool = False,
    has_connector: bool = True,
    pkg_occ: list[list[float]] | None = None,
) -> list[MaterialScan]:
    pkg = MaterialScan(
        material_id="m_pkg",
        role="package_photos",
        page_index=1,
        lines=[
            OCRLine(text=pkg_model, bbox=[0.15, 0.20, 0.35, 0.25], confidence=0.99),
            OCRLine(text=pkg_code, bbox=[0.15, 0.30, 0.42, 0.35], confidence=0.99),
        ],
        occlusion_boxes=pkg_occ or [],
        label_boxes=[[0.12, 0.16, 0.70, 0.40]],
        is_hang_tag_layout=is_hang_tag,
        has_tag_connector=has_connector,
    )
    cert = MaterialScan(
        material_id="m_cert",
        role="certificate_pages",
        page_index=1,
        lines=[
            OCRLine(text=cert_code, bbox=[0.16, 0.20, 0.45, 0.24], confidence=0.99),
            OCRLine(text=cert_models, bbox=[0.16, 0.28, 0.38, 0.32], confidence=0.99),
            OCRLine(text=start_date, bbox=[0.16, 0.36, 0.42, 0.40], confidence=0.99),
            OCRLine(text=end_date, bbox=[0.16, 0.44, 0.42, 0.48], confidence=0.99),
        ],
        label_boxes=[[0.14, 0.16, 0.80, 0.55]],
    )
    return [pkg, cert]


def _base_form(edge_mm: int | None = 150, review_date: str = "2029-07-12") -> dict:
    return {
        "market": "Q",
        "category": "桌面灯",
        "power_mode": "可充电",
        "declared_model": "EDU-753",
        "package_longest_edge_mm": edge_mm,
        "review_date": review_date,
    }


def test_version_config_diff_only_threshold_changed() -> None:
    cfg = load_rules_config()
    d = diff_rule_versions(cfg, "B001@3.0", "B001@3.1")
    assert d["changed"] == [{"parameter": "small_package_threshold_mm", "old": 100, "new": 80}]
    assert "material_code_regex" in d["unchanged"]


def test_applicability_three_valued_short_circuit() -> None:
    cfg = load_rules_config()
    scans = _make_standard_scans()

    # 已知 category 不匹配：即使 power_mode 缺失也必须立即短路判 not_applicable + pass
    res_na = audit_b001({"market": "Q", "category": "练习收纳盒"}, scans, cfg["rules"]["B001@3.0"])
    assert res_na["applicability"] == "not_applicable"
    assert res_na["label"] == "pass"

    # 无假条件但缺失 power_mode：严禁看图猜测 -> unknown + ambiguous
    res_unk = audit_b001({"market": "Q", "category": "桌面灯"}, scans, cfg["rules"]["B001@3.0"])
    assert res_unk["applicability"] == "unknown"
    assert res_unk["label"] == "ambiguous"


def test_90mm_hang_tag_flips_verdict_between_v30_and_v31() -> None:
    """核心灰度验证：同一个 90mm 附签商品，在 B001 v3.0 (<100mm) 通过，在 v3.1 (<80mm) 驳回。"""
    cfg = load_rules_config()
    scans = _make_standard_scans(is_hang_tag=True, has_connector=True)
    form_90 = _base_form(edge_mm=90)

    r_30 = audit_b001(form_90, scans, cfg["rules"]["B001@3.0"])
    r_31 = audit_b001(form_90, scans, cfg["rules"]["B001@3.1"])

    assert r_30["label"] == "pass"
    assert r_31["label"] == "reject"
    assert r_31["reason_code"] == "carrier_threshold_violation"


@pytest.mark.parametrize(
    ("edge_mm", "expected_v30", "expected_v31"),
    [
        (79, "pass", "pass"),      # 严格 < 80mm：双版本均允许附签
        (80, "pass", "reject"),    # 恰好 80mm（容差=0）：v3.0(<100) pass，v3.1(>=80) reject
        (90, "pass", "reject"),    # [80, 100) 灰度区间：v3.0 pass，v3.1 reject
        (100, "reject", "reject"), # 恰好 100mm（容差=0）：双版本均须外包装，附签 reject
    ],
)
def test_exact_threshold_boundaries_80mm_and_100mm(
    edge_mm: int, expected_v30: str, expected_v31: str
) -> None:
    """锁死 `< 阈值` 允许附签、`>= 阈值` 驳回（容差=0）的精确边界语义。"""
    cfg = load_rules_config()
    hang_tag_scans = _make_standard_scans(is_hang_tag=True, has_connector=True)

    r_30 = audit_b001(_base_form(edge_mm=edge_mm), hang_tag_scans, cfg["rules"]["B001@3.0"])
    r_31 = audit_b001(_base_form(edge_mm=edge_mm), hang_tag_scans, cfg["rules"]["B001@3.1"])

    assert r_30["label"] == expected_v30
    assert r_31["label"] == expected_v31
    if expected_v30 == "reject":
        assert r_30["reason_code"] == "carrier_threshold_violation"
    if expected_v31 == "reject":
        assert r_31["reason_code"] == "carrier_threshold_violation"

    # 对比对照：100mm 直接印制在外包装（非附签）在两个版本下都必须 pass
    if edge_mm == 100:
        direct_scans = _make_standard_scans(is_hang_tag=False)
        assert audit_b001(_base_form(edge_mm=100), direct_scans, cfg["rules"]["B001@3.0"])["label"] == "pass"
        assert audit_b001(_base_form(edge_mm=100), direct_scans, cfg["rules"]["B001@3.1"])["label"] == "pass"


def test_calendar_illegal_date_and_closed_interval_endpoint() -> None:
    cfg = load_rules_config()

    # 2029-02-30 不存在的公历日期 -> reject
    scans_illegal = _make_standard_scans(end_date="有效截止日:2029-02-30")
    r_bad = audit_b001(_base_form(review_date="2029-02-15"), scans_illegal, cfg["rules"]["B001@3.0"])
    assert r_bad["label"] == "reject"
    assert r_bad["reason_code"] == "invalid_calendar_date"

    # 审核日恰好等于有效截止日（闭区间包含端点）-> pass
    scans_edge = _make_standard_scans(end_date="有效截止日:2029-07-12")
    r_ok = audit_b001(_base_form(review_date="2029-07-12"), scans_edge, cfg["rules"]["B001@3.0"])
    assert r_ok["label"] == "pass"


def test_proven_reject_beats_occlusion_and_conflict_beats_reject() -> None:
    cfg = load_rules_config()

    # 包装型号被遮挡，但材料编号已明确少一位（5位数字）-> 已证实违规优先判 reject，不判 ambiguous
    scans_occ_and_bad_code = _make_standard_scans(
        pkg_model="型号:",
        pkg_code="材料编号:QLAB-75382",
        pkg_occ=[[0.20, 0.20, 0.35, 0.25]],
    )
    r_rej = audit_b001(_base_form(), scans_occ_and_bad_code, cfg["rules"]["B001@3.0"])
    assert r_rej["label"] == "reject"
    assert r_rej["reason_code"] == "invalid_material_code"

    # 同包装两份未作废标签存在不同材料编号 -> B001 特别冲突优先判 ambiguous
    scans_conflict = _make_standard_scans()
    scans_conflict[0].lines.append(OCRLine(text="材料编号:QLAB-999999", bbox=[0.15, 0.36, 0.42, 0.39], confidence=0.99))
    r_conf = audit_b001(_base_form(), scans_conflict, cfg["rules"]["B001@3.0"])
    assert r_conf["label"] == "ambiguous"
    assert r_conf["reason_code"] == "conflicting_package_codes"


@pytest.mark.skipif(not DEV_INPUTS.exists(), reason="本地 O2 数据包不存在（CI 环境跳过原图读取）")
def test_local_90mm_contrast_pair_on_real_dataset() -> None:
    # 公开集示例 9 (90mm 附签 @ 3.0 -> pass) 与 示例 10 (同一商品 @ 3.1 -> reject)
    r30 = run_unit_from_dataset("u463143f504a9b3bb8fb5fb712fd216b5", DEV_INPUTS)
    r31 = run_unit_from_dataset("uacad3509c7458635ad08e059c417da11", DEV_INPUTS)
    assert r30["label"] == "pass"
    assert r31["label"] == "reject"
    assert r31["reason_code"] == "carrier_threshold_violation"
