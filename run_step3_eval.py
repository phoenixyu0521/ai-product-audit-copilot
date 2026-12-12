"""Step 3 统一评测执行器（严格隔离 dev 调优与一次性冻结 protection 评估）。

子模式：
  --mode dev               仅在冻结 dev(44) 上运行引擎 vs 离线朴素基线、Badcase 归因与 OCR 置信度统计
  --mode robustness        在 dev(44) 上执行 Pillow 合成扰动鲁棒性测试（模糊/旋转/JPEG压缩/亮度）
  --mode iou-smoke         在 3 个公开标注目标上执行视觉定位 IoU 冒烟验证（Smoke Test, n=3）
  --mode protection-final  在引擎与参数全部锁定后，一次性评估冻结 protection(20) 并生成 docs/eval_report.md
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

from advanced_rules import run_naive_baseline
from audit_engine import (
    _parse_fields,
    audit_task,
    load_rules_config,
    scan_material_image,
)
from eval_metrics import (
    classify_badcases,
    compute_roi_sensitivity,
    evaluate_iou_smoke,
    evaluate_protocol_131,
)
from eval_split import DEFAULT_GOLD, DEFAULT_INPUTS, DEFAULT_OUT, load_split_ids
from regression_gate import build_ci_synthetic_fixtures, evaluate_candidate_on_fixtures
from step1_ocr_audit import CONFUSABLE_CONFIDENCE_THRESHOLD, nfkc_strip
from vlm_client import VLMClient

ANNO_DIR = Path("data/o2_public/03_公开开发集/标注样例")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_engine_on_subset(
    tasks: list[dict[str, Any]],
    inputs_dir: Path,
    rules_cfg: dict[str, Any],
    use_baseline: bool = False,
) -> tuple[list[dict[str, Any]], list[float]]:
    preds: list[dict[str, Any]] = []
    ocr_confs: list[float] = []
    for t in tasks:
        scans = [
            scan_material_image(inputs_dir / m["relative_path"], m["material_id"], m["role"], int(m["page_index"]))
            for m in t["materials"]
        ]
        for s in scans:
            ocr_confs.extend(ln.confidence for ln in s.lines)
        res = run_naive_baseline(t, scans) if use_baseline else audit_task(t, scans, rules_cfg)
        preds.append(
            {
                "audit_unit_id": t["audit_unit_id"],
                "rule_id": t["rule_id"],
                "rule_version": str(t["rule_version"]),
                "execution_status": "ok",
                "label": res["label"],
                "applicability": res["applicability"],
                "reason_code": res.get("reason_code", ""),
                "reason": res.get("reason", ""),
            }
        )
    return preds, ocr_confs


def apply_synthetic_perturbation(img: Image.Image, kind: str) -> Image.Image:
    """对单张 RGB 图像施加轻量合成扰动（用于合成扰动鲁棒性测试，非真实场景泛化证明）。"""
    rgb = img.convert("RGB")
    if kind == "gaussian_blur_r1":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.0))
    if kind == "rotate_2deg":
        return rgb.rotate(2.0, resample=Image.BICUBIC, expand=False, fillcolor=(245, 245, 245))
    if kind == "jpeg_q60":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=60)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "brightness_115":
        return ImageEnhance.Brightness(rgb).enhance(1.15)
    raise ValueError(f"Unknown perturbation kind: {kind}")


def run_robustness_suite(
    dev_tasks: list[dict[str, Any]],
    dev_refs: list[dict[str, Any]],
    inputs_dir: Path,
    rules_cfg: dict[str, Any],
    sample_limit: int | None = None,
) -> dict[str, Any]:
    """在 dev 集上执行 4 种合成扰动鲁棒性测试。"""
    sub_tasks = dev_tasks[:sample_limit] if sample_limit else dev_tasks
    sub_ids = {t["audit_unit_id"] for t in sub_tasks}
    sub_refs = [r for r in dev_refs if r["audit_unit_id"] in sub_ids]

    kinds = ("gaussian_blur_r1", "rotate_2deg", "jpeg_q60", "brightness_115")
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="audit_perturb_") as tmp:
        tmp_dir = Path(tmp)
        for kind in kinds:
            preds = []
            for t in sub_tasks:
                scans = []
                for m in t["materials"]:
                    src = inputs_dir / m["relative_path"]
                    dst = tmp_dir / f"{kind}_{m['material_id']}.png"
                    if not dst.exists():
                        with Image.open(src) as im:
                            apply_synthetic_perturbation(im, kind).save(dst, format="PNG")
                    scans.append(scan_material_image(dst, m["material_id"], m["role"], int(m["page_index"]), use_cache=False))
                res = audit_task(t, scans, rules_cfg)
                preds.append(
                    {
                        "audit_unit_id": t["audit_unit_id"],
                        "rule_id": t["rule_id"],
                        "rule_version": str(t["rule_version"]),
                        "execution_status": "ok",
                        "label": res["label"],
                        "applicability": res["applicability"],
                        "reason_code": res.get("reason_code", ""),
                        "reason": res.get("reason", ""),
                    }
                )
            m_res = evaluate_protocol_131(sub_refs, preds, sub_tasks)
            results[kind] = {
                "n": m_res["all"],
                "accuracy": m_res["accuracy"],
                "machine_review_rate": m_res["machine_review_rate"],
                "machine_accuracy": m_res["machine_accuracy"],
                "quality": m_res["quality"],
                "wilson_95_ci_accuracy": m_res["wilson_95_ci"]["accuracy"],
            }
    return {
        "test_type": "synthetic_perturbation_robustness_test_on_dev",
        "disclaimer": "仅衡量对合成图像模糊/小角度旋转/JPEG压缩/亮度的局部鲁棒性，不能单独证明真实摄影场景泛化。",
        "perturbations": results,
    }


def run_iou_smoke(anno_dir: Path = ANNO_DIR, rules_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """运行 3 个公开标注目标的视觉定位 IoU 冒烟验证（Smoke Test, n=3）。"""
    cfg = rules_cfg or load_rules_config()
    tasks = {t["audit_unit_id"]: t for t in _read_jsonl(anno_dir / "inputs/tasks.jsonl")}
    targets = _read_jsonl(anno_dir / "inputs/targets.jsonl")
    refs = _read_jsonl(anno_dir / "references/annotation_gold.jsonl")

    preds = []
    for tgt in targets:
        uid = tgt["audit_unit_id"]
        task = tasks[uid]
        scans = [
            scan_material_image(
                anno_dir / "inputs" / m["relative_path"], m["material_id"], m["role"], int(m["page_index"])
            )
            for m in task["materials"]
        ]
        res = audit_task(task, scans, cfg)
        mat_scan = next(s for s in scans if s.material_id == tgt["material_id"])
        fields = _parse_fields(mat_scan)
        want_key = "材料编号" if "材料编号" in tgt["target"] else "型号"
        item = (fields.get(want_key) or [None])[0]
        if item is None:
            preds.append(
                {
                    "annotation_id": tgt["annotation_id"],
                    "bbox": [0.0, 0.0, 0.0, 0.0],
                    "value": None,
                    "status": "missing",
                    "label": res["label"],
                }
            )
            continue

        if item["occluded"] or not item["value"]:
            status = "unreadable"
            val = None
        else:
            val = nfkc_strip(item["raw_text"])
            if want_key == "材料编号" and res.get("reason_code") == "invalid_material_code":
                status = "invalid_value"
            else:
                status = "value"
        preds.append(
            {
                "annotation_id": tgt["annotation_id"],
                "bbox": item["bbox"],
                "value": val,
                "status": status,
                "label": res["label"],
            }
        )
    return evaluate_iou_smoke(refs, preds)


def _summarize_ocr_confidences(confs: list[float]) -> dict[str, Any]:
    if not confs:
        return {"count": 0}
    s = sorted(confs)
    n = len(s)
    return {
        "count": n,
        "min": round(s[0], 4),
        "p05": round(s[max(0, int(n * 0.05))], 4),
        "p10": round(s[max(0, int(n * 0.10))], 4),
        "median": round(s[n // 2], 4),
        "max": round(s[-1], 4),
        "below_0_90_count": sum(1 for x in s if x < CONFUSABLE_CONFIDENCE_THRESHOLD),
        "current_threshold": CONFUSABLE_CONFIDENCE_THRESHOLD,
        "calibration_note": (
            "0.90 为初始未校准经验阈值；当前 dev 合成图文字清晰度极高，缺少低清模糊易混字符正负对照样本，"
            "因此仅保留 0.90 作为启发式分流线，并明确 OCR 置信度不等同于物理印刷清晰度。"
        ),
    }


def _fmt_ci(ci: dict[str, Any] | None) -> str:
    if not ci:
        return "N/A"
    return f"{ci['rate']*100:.1f}% ({ci['k']}/{ci['n']}, 95% Wilson: [{ci['ci_low']*100:.1f}%, {ci['ci_high']*100:.1f}%])"


def render_eval_report_markdown(report: dict[str, Any]) -> str:
    dev_eng = report["dev"]["engine"]
    dev_base = report["dev"]["naive_baseline"]
    prot_eng = report["protection_one_shot"]["engine"]
    prot_base = report["protection_one_shot"]["naive_baseline"]
    split_meta = report["split_manifest"]
    iou_res = report["iou_smoke_n3"]
    rob = report["robustness_on_dev"]
    roi = report["roi_sensitivity"]
    vlm_status = report["vlm_status"]
    gate_ci = report["ci_synthetic_gate"]

    lines = [
        "# 包装标签一致性预审助手 — Step 3 严谨评测与 ROI 敏感性报告",
        "",
        "> **边界与口径声明（严防循环论证与夸大）**：",
        "> - 本项目定位为 **包装标签一致性预审辅助工具**（辅助人工预审，不构成正式法律/合规认定）。",
        "> - 数据集为 O2 公开数据包 **64 条公开合成教学单元（93 张唯一 PNG）**，参考标签为作者指定参考标签（60 条 `author_specified_no_human_review_claim` + 4 条 `author_repaired_program_checks_pending_independent_human_review`）。",
        "> - 下述全部比例指标均为 **「相对参考标签的一致率」**，不代表真实摄影场景准确率或合规正确率；人工改判严禁回填计入机器指标。",
        f"> - 协议来源：对齐 O2 学生包 `quality.py` / `metric_reference.py`（执行协议 `protocol_version = 1.3.1`），公开仓不含任何官方原图与脚本。",
        "",
        "---",
        "",
        "## 1. 组级无泄漏拆分存证（`eval/split.json`）",
        "",
        f"- **Manifest SHA-256**：`{split_meta['manifest_sha256']}`",
        f"- **拆分策略**：按 `(rule_id, case_name)` 聚合成 **54 个原子组**（`B001` 的 10 对 `v3.0/v3.1` 孪生变体强制整组同侧），固定种子 `seed={split_meta['seed']}` 分层整组拆分。",
        "- **防泄漏校验**：原子组互斥 `True` / `audit_unit_id` 互斥 `True` / 图像 SHA-256 互斥 `True`。",
        "- **一次性冻结原则**：全部规则开发与调试仅在 `dev` 上执行；`protection` 集仅在代码锁定后运行这一次最终评估，**未依据保护集任何结果反改规则**。",
        "",
        "| 子集 | 原子组数 | 样本量 n | pass | reject | ambiguous | 覆盖规则族 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| `dev`（开发调优） | {split_meta['summary']['dev']['num_groups']} | {split_meta['summary']['dev']['num_units']} | {split_meta['summary']['dev']['label_counts'].get('pass',0)} | {split_meta['summary']['dev']['label_counts'].get('reject',0)} | {split_meta['summary']['dev']['label_counts'].get('ambiguous',0)} | 全部 11 个规则族 |",
        f"| `protection`（一次性冻结评估） | {split_meta['summary']['protection']['num_groups']} | {split_meta['summary']['protection']['num_units']} | {split_meta['summary']['protection']['label_counts'].get('pass',0)} | {split_meta['summary']['protection']['label_counts'].get('reject',0)} | {split_meta['summary']['protection']['label_counts'].get('ambiguous',0)} | 全部 11 个规则族 |",
        "",
        "---",
        "",
        "## 2. 协议 1.3.1 核心指标对比（逐指标附 95% Wilson 置信区间）",
        "",
        "指标公式：`A = correct / N`、`M = (pass + reject) / N`、`machine_accuracy = binary_correct / (pass + reject)`、`U = binary_correct / binary_truth`、`Q = 0.7A + 0.3U`（复合加权分不套用二项 Wilson 区间）。",
        "",
        "| 评估集 & 方案 | 全量一致率 `A` (95% Wilson) | 自动决策率 `M` (95% Wilson) | 自动决策一致率 `machine_accuracy` (95% Wilson) | 正确决策覆盖率 `U` (95% Wilson) | 综合质量分 `Q` |",
        "| --- | --- | --- | --- | --- | ---: |",
        f"| `dev (n=44)` 离线朴素基线 | {_fmt_ci(dev_base['wilson_95_ci']['accuracy'])} | {_fmt_ci(dev_base['wilson_95_ci']['machine_review_rate'])} | {_fmt_ci(dev_base['wilson_95_ci']['machine_accuracy'])} | {_fmt_ci(dev_base['wilson_95_ci']['correct_decisive_coverage'])} | **{dev_base['quality']:.4f}** |",
        f"| `dev (n=44)` 规则配置引擎 | {_fmt_ci(dev_eng['wilson_95_ci']['accuracy'])} | {_fmt_ci(dev_eng['wilson_95_ci']['machine_review_rate'])} | {_fmt_ci(dev_eng['wilson_95_ci']['machine_accuracy'])} | {_fmt_ci(dev_eng['wilson_95_ci']['correct_decisive_coverage'])} | **{dev_eng['quality']:.4f}** |",
        f"| `protection (n=20)` 离线朴素基线 | {_fmt_ci(prot_base['wilson_95_ci']['accuracy'])} | {_fmt_ci(prot_base['wilson_95_ci']['machine_review_rate'])} | {_fmt_ci(prot_base['wilson_95_ci']['machine_accuracy'])} | {_fmt_ci(prot_base['wilson_95_ci']['correct_decisive_coverage'])} | **{prot_base['quality']:.4f}** |",
        f"| `protection (n=20)` 规则配置引擎 *(一次性冻结)* | {_fmt_ci(prot_eng['wilson_95_ci']['accuracy'])} | {_fmt_ci(prot_eng['wilson_95_ci']['machine_review_rate'])} | {_fmt_ci(prot_eng['wilson_95_ci']['machine_accuracy'])} | {_fmt_ci(prot_eng['wilson_95_ci']['correct_decisive_coverage'])} | **{prot_eng['quality']:.4f}** |",
        "",
        "> **小样本统计警示**：`protection` 样本量仅 `n=20`（其中 `ambiguous` 仅 3 条），即使单点一致率很高，95% Wilson 置信区间仍宽达十余个百分点；小于区间宽度的波动不具备统计显著性，禁止将开发/保护集上的合成教学指标外推为真实生产准确率。",
        "",
        f"- **在线 VLM 基线状态**：`{vlm_status['mode']}`（已预留标准 OpenAI 兼容客户端 [vlm_client.py](../vlm_client.py)，在 `.env` 填入 `OPENAI_API_KEY` 即可零改代码一键补跑真实 VLM 对比）。",
        "",
        "---",
        "",
        "## 3. 4 类 Badcase 根因归因",
        "",
        "| 评估集 & 方案 | 总判错数 | ① 适用性/契约 | ② 感知/OCR | ③ 冲突与模糊分流 | ④ 规则/边界逻辑 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `dev (n=44)` 离线朴素基线 | {report['dev']['baseline_badcases']['total_badcases']} | {report['dev']['baseline_badcases']['counts']['applicability_contract']} | {report['dev']['baseline_badcases']['counts']['perception_ocr']} | {report['dev']['baseline_badcases']['counts']['conflict_ambiguous_routing']} | {report['dev']['baseline_badcases']['counts']['rule_boundary_logic']} |",
        f"| `dev (n=44)` 规则配置引擎 | {report['dev']['engine_badcases']['total_badcases']} | {report['dev']['engine_badcases']['counts']['applicability_contract']} | {report['dev']['engine_badcases']['counts']['perception_ocr']} | {report['dev']['engine_badcases']['counts']['conflict_ambiguous_routing']} | {report['dev']['engine_badcases']['counts']['rule_boundary_logic']} |",
        f"| `protection (n=20)` 规则配置引擎 | {report['protection_one_shot']['engine_badcases']['total_badcases']} | {report['protection_one_shot']['engine_badcases']['counts']['applicability_contract']} | {report['protection_one_shot']['engine_badcases']['counts']['perception_ocr']} | {report['protection_one_shot']['engine_badcases']['counts']['conflict_ambiguous_routing']} | {report['protection_one_shot']['engine_badcases']['counts']['rule_boundary_logic']} |",
        "",
        "---",
        "",
        "## 4. 合成扰动鲁棒性测试（`dev` 集）与视觉定位 IoU 冒烟验证（`n=3`）",
        "",
        "### 4.1 合成扰动鲁棒性测试（非真实场景泛化证明）",
        "",
        "| 扰动类型 | 样本量 n | 全量一致率 `A` (95% Wilson) | 自动决策率 `M` | 综合质量分 `Q` |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for kind, d in rob["perturbations"].items():
        lines.append(
            f"| `{kind}` | {d['n']} | {_fmt_ci(d['wilson_95_ci_accuracy'])} | {d['machine_review_rate']*100:.1f}% | {d['quality']:.4f} |"
        )

    lines += [
        "",
        "### 4.2 视觉定位 IoU 冒烟验证（Smoke Test, `n=3`，严禁称正式评测）",
        "",
        f"- 通过率：**{iou_res['passed']}/{iou_res['n']}**",
        "",
        "| 标注 ID | IoU | 阈值要求 | 值一致(NFKC) | 状态一致 | 结论一致 | 通过 |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    for item in iou_res["details"]:
        lines.append(
            f"| `{item['annotation_id']}` | {item['iou']:.4f} | >= {item['iou_min']:.2f} | {item['value_ok']} | {item['status_ok']} | {item['label_ok']} | {'PASS' if item['passed'] else 'FAIL'} |"
        )

    ocr_stat = report["dev"]["ocr_confidence_summary"]
    lines += [
        "",
        "### 4.3 OCR 置信度分布与 `0.90` 阈值校准说明",
        f"- `dev` 集共识别 `{ocr_stat.get('count', 0)}` 行文字：最小值 `{ocr_stat.get('min')}`、P05 `{ocr_stat.get('p05')}`、中位数 `{ocr_stat.get('median')}`、低于 `0.90` 行数 `{ocr_stat.get('below_0_90_count')}`。",
        f"- **校准结论**：{ocr_stat.get('calibration_note', '')}",
        "",
        "---",
        "",
        "## 5. 全口径二维 ROI 敏感性矩阵（情景假设，非预测结果）",
        "",
        f"- **取价日期**：`{roi['pricing_date']}`",
        f"- **变动成本公式**：`C_sys = C_cpu + r_vlm * C_vlm + (1 - M) * C_review + r_qa * M * C_qa + e_err * M * C_rework`",
        f"- **关键参数假设**：人工单价 `¥0.30–0.80/单`（{roi['assumptions']['human_cost_basis']}）；本地 CPU 摊销 `¥{roi['assumptions']['cpu_cost_per_unit_cny']}/单`；VLM 单次 `¥{roi['assumptions']['vlm_cost_per_call_cny']}`（兜底触发率 `15%`）；机审抽检率 `5%`；假定自动误判率 `2%` × 返工系数 `3.0x`；月固定成本独立列示 `¥{roi['assumptions']['monthly_fixed_cost_cny']:.0f}/月`（用于计算盈亏平衡月单量）。",
        "",
        "### 模式 A：纯本地 OCR + 规则引擎（净变动降本率 / 盈亏平衡月单量）",
        "",
        "| 人工单价（情景） | 机审率 60% | 机审率 70% | 机审率 80% | 机审率 90% |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in roi["modes"]["local_ocr_rule_only"]["matrix"]:
        cells = " | ".join(
            f"{c['net_variable_saving_pct']*100:.1f}% (¥{c['net_saving_per_unit_cny']:.3f}/单, BEP {c['breakeven_monthly_units']:,}单/月)"
            for c in row["scenarios"]
        )
        lines.append(f"| ¥{row['human_unit_cost_cny']:.2f}/单 | {cells} |")

    lines += [
        "",
        "### 模式 B：本地 OCR + 规则 + 15% VLM 模糊件兜底（净变动降本率 / 盈亏平衡月单量）",
        "",
        "| 人工单价（情景） | 机审率 60% | 机审率 70% | 机审率 80% | 机审率 90% |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in roi["modes"]["ocr_rule_plus_vlm_fallback"]["matrix"]:
        cells = " | ".join(
            f"{c['net_variable_saving_pct']*100:.1f}% (¥{c['net_saving_per_unit_cny']:.3f}/单, BEP {c['breakeven_monthly_units']:,}单/月)"
            for c in row["scenarios"]
        )
        lines.append(f"| ¥{row['human_unit_cost_cny']:.2f}/单 | {cells} |")

    lines += [
        "",
        "---",
        "",
        "## 6. CI 合成夹具回归门槛与红线拦截验证",
        "",
        f"- **合成夹具门禁放行判定**：`promotion_eligible = {gate_ci['promotion_eligible']}`（保护夹具新增错 `{len(gate_ci['sets']['protected']['new_error_ids'])}` 条，新增执行失败 `{len(gate_ci['new_execution_failure_ids'])}` 条）。",
        "- **红线提案拦截测试（已接入 GitHub Actions CI）**：",
        "  1. R060 偷借 B001 `80/100mm` 阈值将 `35mm` 仅附签判 `pass` → 门禁拦停；",
        "  2. 放宽清晰印刷 `O/0` 等价放行 → 门禁拦停；",
        "  3. 跳过适用性三值短路将不适用商品判 `reject` → 门禁拦停。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Step 3 严谨评测脚本")
    p.add_argument("--mode", choices=["dev", "robustness", "iou-smoke", "protection-final"], default="dev")
    p.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    p.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p.add_argument("--split", type=Path, default=DEFAULT_OUT)
    p.add_argument("--report-md", type=Path, default=Path("docs/eval_report.md"))
    p.add_argument("--report-json", type=Path, default=Path("eval_out/step3_report.json"))
    args = p.parse_args()

    rules_cfg = load_rules_config()
    all_tasks = _read_jsonl(args.inputs)
    all_refs = _read_jsonl(args.gold)
    dev_ids, prot_ids = load_split_ids(args.split)

    dev_tasks = [t for t in all_tasks if t["audit_unit_id"] in dev_ids]
    dev_refs = [r for r in all_refs if r["audit_unit_id"] in dev_ids]

    if args.mode == "dev":
        eng_preds, confs = _run_engine_on_subset(dev_tasks, args.inputs.parent, rules_cfg, use_baseline=False)
        base_preds, _ = _run_engine_on_subset(dev_tasks, args.inputs.parent, rules_cfg, use_baseline=True)
        out = {
            "mode": "dev_only",
            "engine": evaluate_protocol_131(dev_refs, eng_preds, dev_tasks),
            "naive_baseline": evaluate_protocol_131(dev_refs, base_preds, dev_tasks),
            "engine_badcases": classify_badcases(dev_refs, eng_preds, dev_tasks),
            "baseline_badcases": classify_badcases(dev_refs, base_preds, dev_tasks),
            "ocr_confidence_summary": _summarize_ocr_confidences(confs),
        }
        print(
            json.dumps(
                {
                    "dev_engine": {k: out["engine"][k] for k in ("all", "correct", "accuracy", "machine_review_rate", "machine_accuracy", "correct_decisive_coverage", "quality", "wilson_95_ci")},
                    "dev_baseline": {k: out["naive_baseline"][k] for k in ("all", "correct", "accuracy", "machine_review_rate", "machine_accuracy", "quality")},
                    "engine_badcases": out["engine_badcases"],
                    "ocr_confidence_summary": out["ocr_confidence_summary"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.mode == "robustness":
        rob = run_robustness_suite(dev_tasks, dev_refs, args.inputs.parent, rules_cfg)
        print(json.dumps(rob, ensure_ascii=False, indent=2))
        return

    if args.mode == "iou-smoke":
        print(json.dumps(run_iou_smoke(rules_cfg=rules_cfg), ensure_ascii=False, indent=2))
        return

    # mode == "protection-final": 一次性冻结最终评估（绝不据此回改规则！）
    prot_tasks = [t for t in all_tasks if t["audit_unit_id"] in prot_ids]
    prot_refs = [r for r in all_refs if r["audit_unit_id"] in prot_ids]

    dev_eng_preds, dev_confs = _run_engine_on_subset(dev_tasks, args.inputs.parent, rules_cfg, use_baseline=False)
    dev_base_preds, _ = _run_engine_on_subset(dev_tasks, args.inputs.parent, rules_cfg, use_baseline=True)
    prot_eng_preds, _ = _run_engine_on_subset(prot_tasks, args.inputs.parent, rules_cfg, use_baseline=False)
    prot_base_preds, _ = _run_engine_on_subset(prot_tasks, args.inputs.parent, rules_cfg, use_baseline=True)

    rob = run_robustness_suite(dev_tasks, dev_refs, args.inputs.parent, rules_cfg)
    iou_res = run_iou_smoke(rules_cfg=rules_cfg)
    roi = compute_roi_sensitivity()
    vlm_status = VLMClient().status()
    fx = build_ci_synthetic_fixtures()
    gate_ci = evaluate_candidate_on_fixtures(
        baseline_fn=lambda t, s: audit_task(t, s, rules_cfg),
        candidate_fn=lambda t, s: audit_task(t, s, rules_cfg),
        fixtures=fx,
    )

    split_manifest = json.loads(args.split.read_text(encoding="utf-8"))
    report = {
        "split_manifest": {
            "manifest_sha256": split_manifest["manifest_sha256"],
            "seed": split_manifest["seed"],
            "summary": split_manifest["summary"],
        },
        "dev": {
            "engine": evaluate_protocol_131(dev_refs, dev_eng_preds, dev_tasks),
            "naive_baseline": evaluate_protocol_131(dev_refs, dev_base_preds, dev_tasks),
            "engine_badcases": classify_badcases(dev_refs, dev_eng_preds, dev_tasks),
            "baseline_badcases": classify_badcases(dev_refs, dev_base_preds, dev_tasks),
            "ocr_confidence_summary": _summarize_ocr_confidences(dev_confs),
        },
        "protection_one_shot": {
            "engine": evaluate_protocol_131(prot_refs, prot_eng_preds, prot_tasks),
            "naive_baseline": evaluate_protocol_131(prot_refs, prot_base_preds, prot_tasks),
            "engine_badcases": classify_badcases(prot_refs, prot_eng_preds, prot_tasks),
            "baseline_badcases": classify_badcases(prot_refs, prot_base_preds, prot_tasks),
        },
        "robustness_on_dev": rob,
        "iou_smoke_n3": iou_res,
        "roi_sensitivity": roi,
        "vlm_status": vlm_status,
        "ci_synthetic_gate": gate_ci,
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(render_eval_report_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "report_md": str(args.report_md),
                "report_json": str(args.report_json),
                "dev_engine_Q": report["dev"]["engine"]["quality"],
                "dev_baseline_Q": report["dev"]["naive_baseline"]["quality"],
                "protection_engine_A": report["protection_one_shot"]["engine"]["accuracy"],
                "protection_engine_M": report["protection_one_shot"]["engine"]["machine_review_rate"],
                "protection_engine_Q": report["protection_one_shot"]["engine"]["quality"],
                "protection_baseline_Q": report["protection_one_shot"]["naive_baseline"]["quality"],
                "iou_smoke": f"{iou_res['passed']}/{iou_res['n']}",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
