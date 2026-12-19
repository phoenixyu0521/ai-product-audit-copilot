# Step 3 与 backup 参考实现的 5 条差异复盘

> 本笔记在 `feat/step3-eval-gate` 全部评测、合成扰动、IoU 冒烟验证与本地测试完成后，只读对照 `backup` 分支（`audit_copilot/eval/metrics.py`、`regression_gate.py`、`badcase.py`）整理。

1. **彻底破除循环论证并落地组级无泄漏冻结**：`backup` 直接在全部 64 条开发集上调规则又报 100% 准确率；新版先识别出 B001 的 10 对 `v3.0/v3.1` 同场景孪生变体，通过 `eval_split.py` 按 `(rule_id, case_name)` 原子组冻结拆分 `dev(44) / protection(20)` 并固化 SHA-256 清单 `eval/split.json`，全程仅在 `dev` 开发、最后对 `protection` 执行唯一一次冻结评估。
2. **修正指标命名并逐项补齐 95% Wilson 置信区间**：`backup` 只报单点百分比且将 `U` 混称为机审准确率；新版严格对齐协议 1.3.1 独立报告 `A`、`M`、`machine_accuracy`（自动决策一致率）、`U` 与 `Q = 0.7A + 0.3U`，并为每个二项比例指标计算 95% Wilson 置信区间，显式标出小样本误差边界。
3. **ROI 从单点假设升级为全口径二维情景敏感性矩阵**：`backup` 在 `evaluate_predictions` 里写死单点 `human_cost=0.45`、`ai_cost=0.008` 直接算「降本 79.5%」；新版拆清变动成本（含 5% 抽检与误判返工）与月固定成本，输出纯本地与 +VLM 两套模式的 `人工单价 × 情景机审率` 敏感性矩阵与盈亏平衡月单量（BEP）。
4. **红线拦停从关键词匹配升级为可执行的 CI 行为门禁**：`backup` 的 `audit_change_proposal` 靠检查建议文本里是否含 `"80mm"` / `"O与0等价"` 字符串拦截，无法防住代码层的隐蔽越权；新版在 `regression_gate.py` + `tests/test_step3.py` 中直接用零原图依赖的合成夹具对引擎实际输出做行为级门禁，并焊入 GitHub Actions CI。
5. **补齐合成扰动鲁棒性测试并暴露真实视觉边界**：`backup` 只测干净原图；新版在 `dev` 集上新增模糊/旋转/JPEG 压缩/过曝亮度 4 类合成扰动测试，真实暴露出过曝（`brightness_115`）下灰块遮挡启发式下降至 `93.2%` 的短板，为引入可选 VLM 兜底（`vlm_client.py`）提供量化依据。
