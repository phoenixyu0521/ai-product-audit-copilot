"""确定性业务校验工具：适用性三值短路、型号归一(O≠0/I≠1)、编号格式、公历日期与单位换算。"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any

CODE_RE = re.compile(r"^QLAB-\d{6}$")
BATCH_RE = re.compile(r"^(\d{8})-(\d{3})$")
WEIGHT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(kg|g)\b", re.IGNORECASE)


def nfkc_strip(text: str) -> str:
    """总则默认文本归一化：Unicode NFKC + 去首尾空白，保留内部大小写与标点。"""
    return unicodedata.normalize("NFKC", text).strip()


def normalize_model(text: str) -> str:
    """总则型号归一化：NFKC + 忽略拉丁字母大小写、半角空格和半角连字符；严禁 O/0 或 I/1 等价。"""
    s = nfkc_strip(text)
    s = s.replace(" ", "").replace("-", "")
    return s.lower()


def models_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return normalize_model(a) == normalize_model(b)


def is_valid_material_code(code: str) -> bool:
    """严格校验 QLAB- 后接恰好 6 位十进制数字（前缀大写）。"""
    return bool(CODE_RE.match(nfkc_strip(code)))


def parse_iso_date(text: str) -> dt.date | None:
    """解析真实公历 YYYY-MM-DD（自动拦截 2029-02-30、2031-02-29 等非法日期）。"""
    s = nfkc_strip(text)
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return None
    y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def parse_compact_date(yyyymmdd: str) -> dt.date | None:
    """解析 YYYYMMDD 真实公历日期（供 R014 批次号校验）。"""
    if not re.match(r"^\d{8}$", yyyymmdd):
        return None
    try:
        return dt.date(int(yyyymmdd[:4]), int(yyyymmdd[4:6]), int(yyyymmdd[6:8]))
    except ValueError:
        return None


def check_batch_code(code: str) -> tuple[bool, str]:
    """R014: 校验 YYYYMMDD-NNN 格式及真实公历日期。"""
    s = nfkc_strip(code)
    m = BATCH_RE.match(s)
    if not m:
        return False, f"批次号「{s}」不符合 YYYYMMDD-3位数字 格式"
    date_part, _ = m.groups()
    if parse_compact_date(date_part) is None:
        return False, f"批次号日期「{date_part}」不是合法公历日期"
    return True, f"批次号「{s}」日期与 3 位流水号格式合法"


def parse_weight_to_grams(text: str) -> Decimal | None:
    """R041: 仅允许 g 与 kg 按 1000 倍精确换算（使用 Decimal 避免浮点精度误差）。"""
    s = nfkc_strip(text)
    m = WEIGHT_RE.search(s)
    if not m:
        return None
    val_str, unit = m.groups()
    try:
        val = Decimal(val_str)
    except InvalidOperation:
        return None
    if unit.lower() == "kg":
        return val * Decimal("1000")
    return val


def check_weight_tolerance(w1_g: Decimal, w2_g: Decimal, max_rel: Decimal = Decimal("0.01")) -> tuple[bool, str]:
    """校验两重量均为正数且相差不超过较大值的 1%（闭区间允许恰好等于）。"""
    if w1_g <= 0 or w2_g <= 0:
        return False, f"标称重量须大于 0（正面={w1_g}g，背面={w2_g}g）"
    diff = abs(w1_g - w2_g)
    limit = max(w1_g, w2_g) * max_rel
    if diff <= limit:
        return True, f"正面 {w1_g}g 与背面 {w2_g}g 相差 {diff}g ≤ 允许容差 {limit}g（1%）"
    return False, f"正面 {w1_g}g 与背面 {w2_g}g 相差 {diff}g > 允许容差 {limit}g（1%）"


def eval_b001_applicability(metadata: dict[str, Any], params: dict[str, Any]) -> tuple[str, str]:
    """B001 三值短路适用性判断：任一已知条件为假即短路返回 not_applicable；无假但有缺失返回 unknown。"""
    checks = [
        ("market", params.get("market", "Q")),
        ("category", params.get("category", "桌面灯")),
        ("power_mode", params.get("power_mode", "可充电")),
    ]
    missing: list[str] = []
    for field, expected in checks:
        val = metadata.get(field)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(field)
            continue
        if nfkc_strip(str(val)) != expected:
            return "not_applicable", f"申报 {field}=「{val}」不等于「{expected}」，规则明确不适用"
    if missing:
        return "unknown", f"缺少适用性申报字段：{', '.join(missing)}，严禁看图猜测"
    return "applicable", "满足市场=Q、类别=桌面灯、供电方式=可充电，规则适用"
