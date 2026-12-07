"""从 O2 公开规则包加载规则，并为 11 条核心业务规则（12 个版本）挂载结构化 SOP 与外置参数。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from audit_copilot.config import get_dataset_paths


@dataclass(frozen=True)
class RuleSOP:
    rule_id: str
    version: str
    title: str
    family_id: str
    family_name: str
    rule_text: str
    source_sha256: str
    applicability_desc: str
    parameters: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)
    escalation_triggers: list[str] = field(default_factory=list)
    clarification_gap: str | None = None
    in_public_dev_set: bool = False

    @property
    def key(self) -> str:
        return f"{self.rule_id}@{self.version}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["key"] = self.key
        return data


# 面向 AI 产品治理的结构化 SOP 元数据：把散落在自然语言里的参数、检查点和转人工边界显式沉淀
CORE_SOP_SPECS: dict[str, dict[str, Any]] = {
    "B001@3.0": {
        "family_id": "F00",
        "family_name": "基础复合合规规则",
        "applicability_desc": "市场=Q 且 类别=桌面灯 且 供电方式=可充电（任一明确不符即短路判不适用，未知不得看图猜测）",
        "parameters": {
            "market": "Q",
            "category": "桌面灯",
            "power_mode": "可充电",
            "small_package_threshold_mm": 100,
            "code_pattern": r"^QLAB-\d{6}$",
        },
        "checkpoints": [
            "1. 适用性三值短路判断（market/category/power_mode）",
            "2. 特别冲突优先：同包装多份有效标签编号冲突，或同号有效证明有效期冲突 → 优先转人工(ambiguous)",
            "3. 同标签字段完整：型号（NFKC+去空格连字符，O≠0/I≠1）与材料编号（QLAB-6位数字）须在同一有效标签框内",
            "4. 载体与阈值：包装最长边 ≥ 100mm 须在外包装；< 100mm 允许使用可见连接关系的固定附签",
            "5. 证明文件跨源核验：编号与包装一致、覆盖型号含完整申报型号（禁通配符）、起止日合法且包含 review_date",
        ],
        "escalation_triggers": [
            "适用条件缺失/未知",
            "有效材料存在同号不同有效期或同包装不同编号冲突",
            "关键字段被斜纹遮挡或图像模糊不可读",
            "包装最长边缺失且依赖附签例外",
        ],
        "clarification_gap": None,
    },
    "B001@3.1": {
        "family_id": "F00",
        "family_name": "基础复合合规规则",
        "applicability_desc": "市场=Q 且 类别=桌面灯 且 供电方式=可充电（与 3.0 一致）",
        "parameters": {
            "market": "Q",
            "category": "桌面灯",
            "power_mode": "可充电",
            "small_package_threshold_mm": 80,
            "code_pattern": r"^QLAB-\d{6}$",
        },
        "checkpoints": [
            "1. 适用性三值短路判断（与 3.0 相同）",
            "2. 特别冲突优先（与 3.0 相同）",
            "3. 同标签字段完整（与 3.0 相同）",
            "4. 载体与阈值【变更点】：包装最长边 ≥ 80mm 须在外包装；< 80mm 才允许使用固定附签（90mm 附签件在 3.0 通过、3.1 驳回）",
            "5. 证明文件跨源核验（与 3.0 相同）",
        ],
        "escalation_triggers": [
            "适用条件缺失/未知",
            "有效材料冲突",
            "关键字段不可读或连接关系无法确认",
            "包装最长边缺失且依赖附签例外",
        ],
        "clarification_gap": None,
    },
    "R005@3.0": {
        "family_id": "F01",
        "family_name": "实拍证据完整性",
        "applicability_desc": "全范围适用（按任务 target_field 检查遮挡补证）",
        "parameters": {"requires_business_anchor": True},
        "checkpoints": [
            "1. 检查主图目标字段（如型号）是否清晰无遮挡；无遮挡直接通过",
            "2. 若主图被斜纹遮挡，须提供无遮挡补充视图",
            "3. 按可见业务锚点（如材料编号）核对补图是否同一目标；明确不同编号判驳回，缺锚点无法确认转人工",
        ],
        "escalation_triggers": ["补图缺少共同业务锚点，无法确认是否同一商品/标签"],
        "clarification_gap": None,
    },
    "R010@3.0": {
        "family_id": "F02",
        "family_name": "商品身份与型号",
        "applicability_desc": "全范围适用（包装区分主型号与兼容型号）",
        "parameters": {"model_normalization": "NFKC+casefold+strip_space_hyphen_keep_O0_I1"},
        "checkpoints": [
            "1. 定位包装「主型号」字段，与 declared_model 按总则型号归一化比对",
            "2. 若申报型号仅出现在「兼容型号」中而主型号不匹配，判驳回",
            "3. 主型号被遮挡不可读时，不得用兼容型号替代补全，须转人工",
        ],
        "escalation_triggers": ["主型号区域被遮挡或不可读"],
        "clarification_gap": None,
    },
    "R014@3.0": {
        "family_id": "F03",
        "family_name": "字段完整性与格式",
        "applicability_desc": "全范围适用（批次号格式核验）",
        "parameters": {"batch_regex": r"^(\d{8})-(\d{3})$"},
        "checkpoints": [
            "1. 提取包装「批次号」字段",
            "2. 校验前 8 位是否为真实公历日期 YYYYMMDD（含闰年校验，如 2032-02-29 合法、2031-02-29 非法）",
            "3. 校验连字符后是否恰好 3 位数字流水号",
        ],
        "escalation_triggers": ["批次号字段被遮挡或不可读"],
        "clarification_gap": None,
    },
    "R021@3.0": {
        "family_id": "F04",
        "family_name": "标签位置与载体",
        "applicability_desc": "全范围适用（同标签约束）",
        "parameters": {"require_single_label_border": True},
        "checkpoints": [
            "1. 识别包装中所有可辨认边框的独立标签区域",
            "2. 检查「型号」与「材料编号」是否同时落在同一张标签边框内",
            "3. 分散在两个独立标签框或缺任一字段判驳回；标签边界被遮挡无法确认是否同框转人工",
        ],
        "escalation_triggers": ["标签边框被遮挡导致无法确认两个字段是否在同一标签内"],
        "clarification_gap": None,
    },
    "R026@3.0": {
        "family_id": "F05",
        "family_name": "图形与视觉关系",
        "applicability_desc": "全范围适用（三角点标志结构核验）",
        "parameters": {"required_dots_inside_triangle": 1},
        "checkpoints": [
            "1. 检测闭合三角形边框",
            "2. 检测实心黑点数量及相对位置",
            "3. 须恰好 1 个实心点且严格位于三角形内部；缺圆点、多圆点或点在框外均判驳回",
        ],
        "escalation_triggers": ["标志区域被遮挡导致无法辨认几何结构"],
        "clarification_gap": None,
    },
    "R035@3.0": {
        "family_id": "F06",
        "family_name": "警示与说明内容",
        "applicability_desc": "全范围适用（按 language_mode 核对精确警示句）",
        "parameters": {"zh_phrase": "保持干燥", "en_phrase": "Keep dry"},
        "checkpoints": [
            "1. 读取任务申报 language_mode（中文 / 英文 / 双语）",
            "2. 中文须含「保持干燥」，英文须精确匹配「Keep dry」（区分大小写），双语须两者兼备",
            "3. 中文不可替代英文，大小写不符（如 keep dry / KEEP DRY）判驳回",
        ],
        "escalation_triggers": ["语言模式未知或警示文案区域被遮挡"],
        "clarification_gap": None,
    },
    "R041@3.0": {
        "family_id": "F07",
        "family_name": "参数与数值关系",
        "applicability_desc": "全范围适用（双面标称重量容差）",
        "parameters": {"max_relative_diff": 0.01, "allowed_units": ["g", "kg"]},
        "checkpoints": [
            "1. 分别读取正面（front）与背面（back）标称重量，按 1kg=1000g 精确换算为克",
            "2. 校验两值均大于 0，且 |w1 - w2| <= 0.01 * max(w1, w2)（闭区间，恰好 1% 允许）",
            "3. 任一面重量被遮挡不可读时转人工",
        ],
        "escalation_triggers": ["正面或背面重量字段不可读"],
        "clarification_gap": None,
    },
    "R048@3.0": {
        "family_id": "F08",
        "family_name": "证明文件结构与时效",
        "applicability_desc": "全范围适用（撤回日期边界核验）",
        "parameters": {"withdrawal_exclusive": True},
        "checkpoints": [
            "1. 读取证明文件签发日、有效起始/截止日及任务提供的 withdrawal_date",
            "2. 若 withdrawal_date 合法但早于签发日，属时间逻辑矛盾，优先转人工(ambiguous)",
            "3. review_date >= withdrawal_date 判驳回（撤回当天起失效）；早于撤回日则继续校验有效期闭区间",
        ],
        "escalation_triggers": ["撤回日早于签发日（规则定义的时间矛盾）", "关键日期不可读"],
        "clarification_gap": None,
    },
    "R050@3.0": {
        "family_id": "F09",
        "family_name": "跨材料关系核验",
        "applicability_desc": "全范围适用（套装组件 ID 与型号逐项对应）",
        "parameters": {"supports_list_and_matrix": True},
        "checkpoints": [
            "1. 解析证明文件中的组件对应关系（支持「a → EDU-753」列表式或带图例的 N×M 矩阵表）",
            "2. 逐项比对 declared_components 中的 (component_id, model) 映射",
            "3. 若已证实存在错配/漏项，即使其他格被遮挡仍优先判驳回；无错配但关键项被遮挡则转人工",
        ],
        "escalation_triggers": ["无已证实错配，但部分必填组件项或矩阵格被斜纹遮挡"],
        "clarification_gap": None,
    },
    "R060@3.0": {
        "family_id": "F10",
        "family_name": "适用条件与规则边界",
        "applicability_desc": "练习盒商品（含未定义「较小」阈值语义缺口）",
        "parameters": {"small_threshold_mm": None},
        "checkpoints": [
            "1. 不依赖语义缺口的分支正常执行：型号已直接印在外包装上 → 判通过；外包装与附签均无型号 → 判驳回",
            "2. 若型号位于附签上，需判断盒子是否属于「较小」：因规则未定义阈值且严禁借用 B001/R022 数值，须转人工(ambiguous)并触发规则澄清",
        ],
        "escalation_triggers": ["型号仅出现在附签上，触发未定义「较小」阈值缺口", "包装视图/字段路径不可确认"],
        "clarification_gap": "原文及附件均未定义「较小」的尺寸范围或判别标准；禁止借用其他规则的 80mm/100mm 补齐，也不得因此把不依赖该缺口的场景一刀切判 ambiguous。",
    },
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rule_catalog(rules_dir: Path | None = None, core_only: bool = False) -> dict[str, RuleSOP]:
    """加载公开规则包。core_only=True 时仅返回公开开发集涉及的 12 条核心规则版本。"""
    base = rules_dir or get_dataset_paths()["rules_dir"]
    raw_rules: list[dict[str, Any]] = []

    for fname in ("基础规则B001_3.0.json", "基础规则B001_3.1.json"):
        p = base / fname
        if p.exists():
            raw_rules.append(json.loads(p.read_text(encoding="utf-8")))

    adv_path = base / "进阶规则60条.jsonl"
    if adv_path.exists():
        for line in adv_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rules.append(json.loads(line))

    catalog: dict[str, RuleSOP] = {}
    for item in raw_rules:
        rid = item["rule_id"]
        ver = str(item["version"])
        key = f"{rid}@{ver}"
        spec = CORE_SOP_SPECS.get(key)
        in_dev = spec is not None
        if core_only and not in_dev:
            continue
        catalog[key] = RuleSOP(
            rule_id=rid,
            version=ver,
            title=item.get("title", rid),
            family_id=(spec or {}).get("family_id", item.get("rule_family_id", "F00")),
            family_name=(spec or {}).get("family_name", item.get("rule_family", "基础规则")),
            rule_text=item.get("rule_text", ""),
            source_sha256=_sha256_text(item.get("rule_text", "")),
            applicability_desc=(spec or {}).get("applicability_desc", "按原文适用条件执行"),
            parameters=(spec or {}).get("parameters", {}),
            checkpoints=(spec or {}).get("checkpoints", []),
            escalation_triggers=(spec or {}).get("escalation_triggers", []),
            clarification_gap=(spec or {}).get("clarification_gap"),
            in_public_dev_set=in_dev,
        )
    return catalog
