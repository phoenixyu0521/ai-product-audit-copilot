# Step 2 与 backup 参考实现的 5 条差异复盘

> 本笔记在 `feat/step2-rule-config-engine` 本地 13/13 测试全部通过后，只读对照 `backup` 分支（`audit_copilot/rules/catalog.py` 与 `audit_copilot/audit/runner.py`）整理。

1. **配置真正外置**：`backup` 把 `100mm/80mm` 写在 Python 代码字典 `CORE_SOP_SPECS` 中；新版抽成独立 `rules.json`，修改版本阈值完全不碰 `.py` 代码。
2. **补齐特别冲突与作废框排除**：`backup` 未实现「作废」框排除及同包装多编号/同号证明不同有效期冲突检查；新版在 `_parse_fields` 过滤含「作废」标签框，并前置落实 B001 第 5–6 条冲突优先转 `ambiguous`。
3. **消除早退导致的优先级倒挂**：`backup` 按顺序遇到错误就 `return`，若前序字段被遮挡而后序日期已证实非法可能误走 `ambiguous`；新版收集完所有检查项后统一按 `special_conflict -> proven_reject -> decisive_ambiguous -> pass` 裁决。
4. **继承四级易混字符分流**：`backup` 用布尔 `models_equal()` 一刀切判 `reject`；新版直接复用 Step 1 的 `compare_model()`，保留低置信度 `O/0`、`I/1` 转人工的容错通道。
5. **纯数据结构解耦 CI 与原图**：新版引入 `MaterialScan` 纯数据对象，`audit_b001` 不依赖磁盘 PNG，使 GitHub Actions CI 无需上传数据包原图即可验证全部规则与版本边界。
