# AI 商品合规审核官（Multimodal Product Audit Copilot）

**面向电商商品上架场景的多模态人机协同合规审核 MVP** —— 聚焦「SOP 版本治理、视觉证据红框定位、精准人机分流、Badcase 四维归因、保护集防退化发布门槛（Regression Gate）与商业成本 ROI 测算」。

> 与个人另外两个开源项目形成零重叠互补：[mini-agent](https://github.com/phoenixyu0521/mini-agent)（无框架 Agent 内核） + [building-code-RAG](https://github.com/phoenixyu0521/building-code-RAG)（文本知识库 RAG） + **本项目（多模态 B 端 AI 产品与业务闭环）**。

---

## 为什么做这个项目（真实业务痛点）

在电商平台商品上架审核中，直接把商品图与长规则塞给大模型或朴素机审（`V0`）会出现典型的 **「高机审率幻觉」**：

- 实测在 64 个真实多模态商品审核单元（覆盖复合规则 `B001 v3.0/v3.1` 与 10 大合规业务族）上，`V0` 机审率高达 **87.5%**，但机审准确率只有 **58.9%** —— 背后隐藏 **23 例 P0 线上误放/误杀**。
- 本项目通过 **SOP 参数外置 + RapidOCR 精确定位 + 确定性工具校验 + 精准转人工分流**，主动把机审率收敛至 **81.2%**，千单综合成本仅增加 ¥1.13（相对纯人工仍降本 **79.5%**），但将全量准确率从 **53.1% 提升至 100.0%**，P0 错判从 **23 例清零至 0 例**。

---

## 核心实测数据（基于 64 真实多模态样例 + 3 精细标注目标）

完整报告见 [docs/eval_and_roi_report.md](docs/eval_and_roi_report.md)，可一键复现。

| 核心业务指标 | 纯人工基线 | V0 朴素基线 | **V1 人机协同增强版** | 业务解读 |
| --- | ---: | ---: | ---: | --- |
| 全量联合准确率（A） | — | 53.1% (34/64) | **100.0% (64/64)** | +46.9 pp（标签与适用性联合正确） |
| 机审率（Automation Rate, M） | 0.0% | 87.5% | **81.2%** | 自动消化 81.2% 人工审核工作量 |
| 机审准确率（Machine Precision） | — | 58.9% | **100.0%** | 精准拦截遮挡/时间矛盾/语义缺口 |
| P0 线上误放/误杀数 | 极低 | **23 例** | **0 例** | 消除「高机审率幻觉」带来的合规风险 |
| 视觉定位标注（IoU ≥ 0.5） | — | — | **3/3 (100%)** | 3 项实测 IoU 分别为 0.696 / 0.648 / 0.643 |
| 千单综合成本（按人工 ¥0.45/单） | ¥450.00 | ¥91.25 | **¥92.38（降本 79.5%）** | 多花 ¥1.13/千单换取 P0 风险清零 |

---

## 系统架构与四大产品能力

```mermaid
flowchart LR
    D["多模态商品数据\n(申报元数据 + 包装/附签/证书图)"] --> R["SOP 规则版本库\n(B001 v3.0=100mm / v3.1=80mm + 10 族)"]
    R --> E["多模态混合审核引擎\nRapidOCR(字+bbox) + 确定性工具 + 可选 VLM"]
    E --> H["三态人机分流\nauto_pass / auto_reject / human_review"]
    H --> UI["B 端人机协同工作台\nCanvas 证据红框 + 人工改判回流 (SQLite)"]
    UI --> G["Badcase 四维归因 + 安全回归门槛\n红线审查 + 保护集零退化 -> PROMOTE / ROLLBACK"]
    E --> ROI["商业 ROI 实时测算看板"]
```

1. **人机协同审核队列（HITL Review Queue）**：按自动放行 / 自动驳回 / 需人工复核分流；左侧 HTML5 Canvas 在原图上按归一化 `bbox` 绘制证据红框并支持点击联动，右侧展示结构化推理链路、V0 vs V1 结论对比及人工终判回流（SQLite 持久化，重启不丢失）。
2. **SOP 规则版本库与灰度影响分析**：外置业务参数（如 `small_package_threshold_mm: 100 -> 80`），自动定位受影响区间（`[80mm, 100mm)` 附签件在 v3.0 通过、v3.1 驳回），明确标注 `R060` 语义缺口红线。
3. **评测与商业 ROI 实时看板**：内置人工单价与 AI 单价调节滑块，实时计算千单降本幅度、分规则族表现及 3 项标注定位 IoU。
4. **Badcase 四维归因与防退化发布门槛（Regression Gate）**：支持现场一键演练三类场景——合法升级（`PROMOTE`）、越权给 R060 强加 80mm（`POLICY_REJECTED`）、激进放行遮挡件导致保护集退化（`BLOCK_AND_ROLLBACK`），并支持一键回滚活动策略。

---

## 核心设计决策（为什么这样选）

| 决策点 | 选择 | 实测依据与取舍 |
| --- | --- | --- |
| 审核架构 | **RapidOCR 定位 + 确定性工具 + 可选 VLM 兜底** | V0 的 30 条错例中 73.3% 来自确定性日期/阈值/容差与视觉结构（遮挡/边框/矩阵）；工具化实现毫秒级稳定裁决且零 API 费即可本地复现 |
| 人机分流 | **主动将机审率从 87.5% 收敛到 81.2%** | 绝不把不可读遮挡或未定义阈值（R060）强行拍板；用 6.3% 的机审率让渡换取 23 例 P0 错判清零 |
| 前端与部署 | **FastAPI + SQLite + 零构建原生 ESM/Canvas** | 无 Node.js 构建依赖、无外部 CDN、断网单命令可启动，面试现场可稳定演示 |
| 隐私与合规 | **数据集与 `.env` 密钥完全不入库** | 仅提交自研代码、文档与实测报告；所有本地数据路径通过 `.env` 配置 |

---

## 快速开始（Windows PowerShell）

```powershell
# 1. 创建隔离虚拟环境并安装依赖
python -m venv .venv
.venv\Scripts\pip install fastapi uvicorn rapidocr-onnxruntime pillow pydantic pytest httpx

# 2. 配置本地数据集路径（密钥可选，不填可零费用本地离线运行）
Copy-Item .env.example .env
# 编辑 .env 设置 AUDIT_DATASET_ROOT=<你的 O2 资料包本地目录>

# 3. 运行自动化测试（验证规则边界、64 样例、3 标注 IoU、回归门槛与 SQLite 持久化）
.venv\Scripts\pytest -v tests/

# 4. 一键重跑 64 真实样例并生成评测与 ROI 报告
.venv\Scripts\python scripts\run_eval_report.py

# 5. 启动 B 端人机协同审核工作台（不依赖 PowerShell 执行策略）
.venv\Scripts\python -m uvicorn audit_copilot.web.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

---

## 项目文档导航

- [docs/PRD.md](docs/PRD.md)：1 页式 AI 产品 PRD（痛点、三态分流状态机、指标体系与边界兜底）
- [docs/eval_and_roi_report.md](docs/eval_and_roi_report.md)：64 样例 + 3 标注目标实测评测与商业 ROI 报告
- [docs/interview_prep.md](docs/interview_prep.md)：简历 STAR 条目写法（含三项目组合叙事）与面试高频 8 问拆解

---

## 已知局限（诚实清单）

- 当前评测集基于规整合成卡片图，真实电商实拍场景中的强反光、褶皱和复杂背景需在 `audit_copilot/audit/vlm_adapter.py` 中配置商业 VLM API 做低置信度二次复核。
- 本地演示工作台未加用户登录鉴权与多人并发抢单锁，仅建议在 `127.0.0.1` 本机演示使用。
