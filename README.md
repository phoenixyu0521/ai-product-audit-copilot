# 包装标签一致性预审助手（AI Product Audit Copilot）

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR_CPU-orange)
![SQLite](https://img.shields.io/badge/Audit_DB-SQLite_WAL-lightgrey)
![CI](https://img.shields.io/badge/CI-GitHub_Actions_53_tests-brightgreen)

> **定位与边界**：面向电商上架场景的 **包装标签一致性预审辅助工具**（辅助人工预审，**不构成正式法律/合规判定**）。全部评测基于公开合成教学集（64 条单元 / 93 张唯一 PNG，作者指定参考标签），报告指标均为「相对参考标签的一致率」，不代表真实摄影场景泛化效果。

---

## 为什么不做又一个「准确率 100%」的玩具 Demo？

本项目最核心的价值不是堆砌大模型，而是完整走通了一套 **「发现评测漏洞 → 建立无泄漏基准 → 暴露真实短板 → 工程硬门禁治理 → 可交互产品闭环」** 的 AI 产品与工程实践：

1. **破除循环论证与孪生变体泄漏**：排查 64 条开发集发现 `B001` 的 20 条实为 **10 对 `v3.0/v3.1` 同场景孪生变体**，改用按 `(rule_id, case_name)` 原子组冻结拆分 `dev(44) / protection(20)`（SHA-256 存证），并对齐协议 `1.3.1` 逐项计算 95% Wilson 置信区间。
2. **用合成扰动诚实暴露算法短板**：在 `dev` 集跑模糊 / 2° 旋转 / JPEG 压缩 / 过曝 4 类扰动，发现过曝（`brightness_115`）下灰块遮挡启发式降至 **`93.2%`**，为分层引入可选 VLM 兜底（[vlm_client.py](vlm_client.py)）提供量化依据。
3. **把红线治理焊进 CI，而不是写在 PPT 里**：用零原图依赖的合成夹具对引擎实际输出做行为级门禁——若 `R060` 偷借 `80/100mm`、放行清晰 `O/0` 或跳过适用性短路，GitHub Actions 直接标红拦停。
4. **去 AI 味、真正可传图交互的离线审单台**：采用 Stitch 方案 A 设计（零外部 CDN），支持双快捷示例一键填充、双图切换 DPR 高清归一化 `bbox` 画布、默认折叠的只追加（append-only）人工改判抽屉与 `60–120mm` 只读反事实灰度滑块。

---

## 工作台实拍界面（合成示例数据，无第三方版权图）

![包装标签一致性预审助手实时运行截图](docs/screenshots/workbench_live.png)

> 注：上图由本地 `127.0.0.1` 实时运行服务 + 无头 Edge 渲染截图，展示全自包含合成占位示例数据（`150mm` 标准单标签通过态与 `90mm` 附签灰度对比记录），不包含任何比赛数据包原图。

---

## 系统架构

```mermaid
flowchart LR
    A["申报表单 + 图片上传"] --> B["EXIF 归一 & OCR / 视觉解析"]
    B --> C["配置化规则引擎 (rules.json)"]
    C --> D["三态结论 + 归一化 bbox 证据"]
    D --> E["FastAPI 工作台 (web/)"]
    D --> F["SQLite WAL 只追加审计表"]
    C --> G["只读反事实阈值滑块 (60-120mm)"]
    C --> H["CI 合成夹具回归门禁"]
    B -. "可选长尾兜底" .-> I["VLM Client (OpenAI 兼容)"]
```

---

## 核心实证结果（协议 `1.3.1` · 相对参考标签一致率）

| 评估集 & 方案 | 全量一致率 `A` (95% Wilson) | 自动决策率 `M` | 自动决策一致率 `machine_accuracy` | 综合质量分 `Q` |
| --- | --- | ---: | --- | ---: |
| `dev (n=44)` 离线朴素基线 | 40.9% `[27.7%, 55.6%]` | 43.2% | 52.6% `[31.7%, 72.7%]` | **0.3721** |
| `dev (n=44)` 规则配置引擎 | 100.0% `[92.0%, 100.0%]` | 79.5% | 100.0% `[90.1%, 100.0%]` | **1.0000** |
| `protection (n=20)` 离线朴素基线 | 20.0% `[8.1%, 41.6%]` | 45.0% | 33.3% `[12.1%, 64.6%]` | **0.1929** |
| `protection (n=20)` 规则配置引擎 *(一次性冻结)* | **100.0%** `[83.9%, 100.0%]` | **85.0%** | **100.0%** `[81.6%, 100.0%]` | **1.0000** |

- **合成扰动鲁棒性测试（`dev`, n=44）**：`jpeg_q60` `100.0%` ｜ `gaussian_blur_r1` `95.5%` ｜ `rotate_2deg` `95.5%` ｜ **`brightness_115` `93.2%`（41/44，`[81.8%, 97.7%]`）**
- **视觉定位 IoU 冒烟验证（Smoke Test, n=3）**：**3/3 通过**（IoU：`0.6958`、`0.6480`、`0.6433`，阈值 `>= 0.50`）
- **全口径二维 ROI 敏感性（情景假设，2026-12-12 取价）**：扣除 5% 抽检、假定 2% × 3x 误判返工后，在人工单价 `¥0.30–0.80/单` × 情景机审率 `60%–90%` 下，纯本地净变动降本 **`52.7%–79.8%`**（月固定成本 ¥1,500 对应盈亏平衡 `2,349–9,482 单/月`）；叠加 15% VLM 兜底后为 `52.0%–79.6%`。

> **当前开放范围边界**：Web 工作台当前仅开放 `B001@3.0/3.1` 交互，其余 10 条规则通过引擎与 CI 评测覆盖；`vlm_client.py` 为独立预留模块、暂未接入 Web 接口。

> 完整统计口径、混淆归因与 ROI 双模式矩阵见 [docs/eval_report.md](docs/eval_report.md)。

---

## 五步渐进演进与对照复盘

每一步均按 `feature branch → PR → GitHub Actions CI 变绿 → Squash merge` 推进，独立实现验收通过后再对照参考实现（`backup` 分支）沉淀差异笔记：

| 阶段 | 核心交付 | 对照复盘笔记 |
| --- | --- | --- |
| Step 1 | EXIF 归一、归一化 `xyxy` 坐标契约（多分辨率/越界/无效框）、四级型号比对与 CI 地基 | [step1_diff.md](docs/notes/step1_diff.md) |
| Step 2 | `rules.json` 外置、`B001 v3.0(100mm)/v3.1(80mm)` 零容差隔离、`79/80/90/100mm` 边界单测 | [step2_diff.md](docs/notes/step2_diff.md) |
| Step 3 | 组级冻结切分、协议 `1.3.1` + Wilson CI、10 条进阶规则、扰动测试、全口径 ROI 与 CI 红线门禁 | [step3_diff.md](docs/notes/step3_diff.md) |
| Step 4a | FastAPI 本机接口、Pillow 上传验真/10MB/UUID 7 天清理、服务端白名单与只追加 SQLite 审计表 | [step4a_diff.md](docs/notes/step4a_diff.md) |
| Step 4b | Stitch 方案 A 离线零 CDN 工作台、双图切换 Canvas、折叠改判抽屉、只读灰度滑块与示例预设 | [step4b_diff.md](docs/notes/step4b_diff.md) |

---

## 本地快速启动（Windows PowerShell / Python 3.12）

```powershell
# 1. 创建虚拟环境并安装依赖
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

# 2. 启动本机工作台（仅绑定 127.0.0.1:8000，无数据集也能用合成占位示例一键体验）
.\.venv\Scripts\python server.py
# 浏览器打开 http://127.0.0.1:8000

# 3. 运行全量自动化测试与 CI 回归门禁（53 项用例）
.\.venv\Scripts\python -m pytest -v tests/
```

- **可选接入真实 VLM**：复制 `.env.example` 为 `.env`，填入 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `VLM_MODEL` 后即可启用 `vlm_client.py`；未配置时自动零费用离线运行。
- **可选挂载本地 O2 公开数据集**：启动前设置环境变量 `AUDIT_DATASET_ROOT`（PowerShell 示例：`$env:AUDIT_DATASET_ROOT = "D:\path\to\o2_public"`；未设置时默认 `data/o2_public`），服务端自动拼接 `03_公开开发集` 并将前端快捷示例切换为本地真图。

---

## 文档导航

- 1 页式产品需求文档：[docs/PRD.md](docs/PRD.md)
- 严谨评测与全口径 ROI 报告：[docs/eval_report.md](docs/eval_report.md)
- 面试 STAR 讲述稿与高频追问：[docs/interview_prep.md](docs/interview_prep.md)
- 冻结无泄漏切分存证清单：[eval/split.json](eval/split.json)

## 数据版权与免责声明

- 本公开仓库**不包含**任何 O2 赛事原图、参考标签、官方评分脚本、本地数据库或 `.env` 密钥。
- 若在本地使用外部公开教学数据包，请严格遵守原数据包许可边界，勿将原图提交至公开仓库。
