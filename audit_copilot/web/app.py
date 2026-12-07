"""FastAPI 后端服务：提供人机协同队列、视觉证据定位、SOP 版本灰度、ROI 测算与回归门槛接口。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audit_copilot.audit.runner import annotate_targets, audit_unit
from audit_copilot.config import get_dataset_paths, load_config
from audit_copilot.eval.badcase import BADCASE_TAXONOMY, build_badcase_report
from audit_copilot.eval.metrics import evaluate_annotations, evaluate_predictions
from audit_copilot.eval.regression_gate import audit_change_proposal, evaluate_regression_gate
from audit_copilot.rules.catalog import load_rule_catalog
from audit_copilot.rules.version_diff import diff_rule_versions
from audit_copilot.web.db import WorkbenchDB

STATIC_DIR = Path(__file__).resolve().parent / "static"


class HumanReviewPayload(BaseModel):
    reviewer_label: str = Field(..., pattern="^(pass|reject|ambiguous)$")
    badcase_category: str = Field(..., pattern="^(confirmed_ok|visual_perception|rule_logic|semantic_gap|evidence_hallucination)$")
    comment: str = Field(default="", max_length=1000)


class GateSimulatePayload(BaseModel):
    scenario: str = Field(..., pattern="^(upgrade_v0_to_v1|bad_r060_threshold|regressive_patch|custom)$")
    rule_id: str = Field(default="B001")
    proposal_text: str = Field(default="")


class RollbackPayload(BaseModel):
    target_strategy: str = Field(..., pattern="^(v0_naive|v1_hybrid)$")
    reason: str = Field(default="人工确认回滚/切换活动策略")


class RuntimeStore:
    """进程内懒加载真实公开集评测结果，支持即时切换策略与动态测算 ROI。"""

    def __init__(self, db_path: Path | None = None):
        self.cfg = load_config()
        self.paths = get_dataset_paths(self.cfg)
        self.db = WorkbenchDB(db_path)
        self._loaded = False
        self.catalog: dict[str, Any] = {}
        self.tasks: list[dict[str, Any]] = []
        self.tasks_by_id: dict[str, dict[str, Any]] = {}
        self.golds: list[dict[str, Any]] = []
        self.golds_by_id: dict[str, dict[str, Any]] = {}
        self.preds_v0: dict[str, dict[str, Any]] = {}
        self.preds_v1: dict[str, dict[str, Any]] = {}
        self.eval_v0: dict[str, Any] = {}
        self.eval_v1: dict[str, Any] = {}
        self.anno_eval: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self.catalog = load_rule_catalog(self.paths["rules_dir"], core_only=True)
        self.tasks = [
            json.loads(x) for x in self.paths["dev_inputs"].read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        self.tasks_by_id = {t["audit_unit_id"]: t for t in self.tasks}
        self.golds = [
            json.loads(x) for x in self.paths["dev_gold"].read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        self.golds_by_id = {g["audit_unit_id"]: g for g in self.golds}

        roi_cfg = self.cfg["roi_assumptions"]
        v0_list = [audit_unit(t, self.catalog, self.paths["dev_inputs"].parent, strategy="v0_naive") for t in self.tasks]
        v1_list = [audit_unit(t, self.catalog, self.paths["dev_inputs"].parent, strategy="v1_hybrid") for t in self.tasks]
        self.preds_v0 = {p["audit_unit_id"]: p for p in v0_list}
        self.preds_v1 = {p["audit_unit_id"]: p for p in v1_list}

        self.eval_v0 = evaluate_predictions(
            self.tasks,
            v0_list,
            self.golds,
            human_cost_per_unit=roi_cfg["human_cost_per_unit_cny"],
            ai_cost_per_unit=roi_cfg["v0_vlm_cost_per_unit_cny"],
        )
        self.eval_v1 = evaluate_predictions(
            self.tasks,
            v1_list,
            self.golds,
            human_cost_per_unit=roi_cfg["human_cost_per_unit_cny"],
            ai_cost_per_unit=roi_cfg["v1_hybrid_cost_per_unit_cny"],
        )

        anno_tasks = [
            json.loads(x) for x in self.paths["anno_tasks"].read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        anno_targets = [
            json.loads(x) for x in self.paths["anno_targets"].read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        anno_golds = [
            json.loads(x) for x in self.paths["anno_gold"].read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        anno_preds = annotate_targets(anno_tasks, anno_targets, self.catalog, self.paths["anno_tasks"].parent)
        self.anno_eval = evaluate_annotations(anno_preds, anno_golds)
        self._loaded = True


def create_app(db_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="AI 商品合规审核官工作台", version="0.1.0")
    store = RuntimeStore(db_path=db_path)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        store.ensure_loaded()
        active = store.db.get_active_strategy()
        reviews = store.db.list_human_reviews()
        return {
            "active_strategy": active,
            "vlm_configured": store.cfg["vlm"]["has_api_key"],
            "dataset_total_units": len(store.tasks),
            "human_reviewed_count": len(reviews),
            "v0": {k: v for k, v in store.eval_v0.items() if k != "per_unit"},
            "v1": {k: v for k, v in store.eval_v1.items() if k != "per_unit"},
            "annotations": store.anno_eval,
            "badcases_v0_count": build_badcase_report(store.eval_v0)["total_badcases"],
            "badcases_v1_count": build_badcase_report(store.eval_v1)["total_badcases"],
        }

    @app.get("/api/queue")
    def api_queue(
        strategy: str = Query(default="active"),
        routing: str = Query(default="all"),
        rule_id: str = Query(default="all"),
        only_badcase: bool = Query(default=False),
    ) -> dict[str, Any]:
        store.ensure_loaded()
        eff_strategy = store.db.get_active_strategy() if strategy == "active" else strategy
        preds = store.preds_v0 if eff_strategy == "v0_naive" else store.preds_v1
        reviews = store.db.list_human_reviews()

        items = []
        for t in store.tasks:
            uid = t["audit_unit_id"]
            p = preds[uid]
            g = store.golds_by_id[uid]
            is_correct = p["label"] == g["label"] and p["applicability"] == g["applicability"]
            if routing != "all" and p["routing"] != routing:
                continue
            if rule_id != "all" and t["rule_id"] != rule_id:
                continue
            if only_badcase and is_correct:
                continue
            items.append(
                {
                    "audit_unit_id": uid,
                    "sample_id": t["sample_id"],
                    "rule_id": t["rule_id"],
                    "rule_version": t["rule_version"],
                    "rule_title": store.catalog[f"{t['rule_id']}@{t['rule_version']}"].title,
                    "label": p["label"],
                    "applicability": p["applicability"],
                    "routing": p["routing"],
                    "reason": p["reason"],
                    "is_correct": is_correct,
                    "gold_label": g["label"],
                    "evidence_count": len(p["evidence"]),
                    "human_review": reviews.get(uid),
                }
            )
        return {"strategy": eff_strategy, "total": len(items), "items": items}

    @app.get("/api/units/{audit_unit_id}")
    def api_unit_detail(audit_unit_id: str) -> dict[str, Any]:
        store.ensure_loaded()
        task = store.tasks_by_id.get(audit_unit_id)
        if not task:
            raise HTTPException(status_code=404, detail="Audit unit not found")
        rkey = f"{task['rule_id']}@{task['rule_version']}"
        rule = store.catalog[rkey]
        materials = [
            {
                **m,
                "image_url": f"/api/assets/{m['relative_path']}",
                "context": task["metadata"].get("material_context", {}).get(m["material_id"], {}),
            }
            for m in task["materials"]
        ]
        reviews = store.db.list_human_reviews()
        return {
            "task": task,
            "materials": materials,
            "rule": rule.to_dict(),
            "pred_v0": store.preds_v0[audit_unit_id],
            "pred_v1": store.preds_v1[audit_unit_id],
            "gold": store.golds_by_id[audit_unit_id],
            "human_review": reviews.get(audit_unit_id),
        }

    @app.post("/api/units/{audit_unit_id}/review")
    def api_submit_review(audit_unit_id: str, payload: HumanReviewPayload) -> dict[str, Any]:
        store.ensure_loaded()
        if audit_unit_id not in store.tasks_by_id:
            raise HTTPException(status_code=404, detail="Audit unit not found")
        saved = store.db.upsert_human_review(
            audit_unit_id=audit_unit_id,
            reviewer_label=payload.reviewer_label,
            badcase_category=payload.badcase_category,
            comment=payload.comment,
        )
        return {"ok": True, "review": saved}

    @app.get("/api/rules")
    def api_rules() -> dict[str, Any]:
        store.ensure_loaded()
        vdiff = diff_rule_versions(store.catalog["B001@3.0"], store.catalog["B001@3.1"])
        # 实时演示同一 90mm 附签商品在 B001 v3.0 与 v3.1 下的灰度对比
        sample_90_v30 = next(
            (t for t in store.tasks if t["rule_id"] == "B001" and t["rule_version"] == "3.0" and t["metadata"].get("package_longest_edge_mm") == 90),
            None,
        )
        sample_90_v31 = next(
            (t for t in store.tasks if t["rule_id"] == "B001" and t["rule_version"] == "3.1" and t["metadata"].get("package_longest_edge_mm") == 90),
            None,
        )
        version_contrast = None
        if sample_90_v30 and sample_90_v31:
            version_contrast = {
                "edge_mm": 90,
                "v3_0": {
                    "audit_unit_id": sample_90_v30["audit_unit_id"],
                    "threshold_mm": 100,
                    "label": store.preds_v1[sample_90_v30["audit_unit_id"]]["label"],
                    "reason": store.preds_v1[sample_90_v30["audit_unit_id"]]["reason"],
                },
                "v3_1": {
                    "audit_unit_id": sample_90_v31["audit_unit_id"],
                    "threshold_mm": 80,
                    "label": store.preds_v1[sample_90_v31["audit_unit_id"]]["label"],
                    "reason": store.preds_v1[sample_90_v31["audit_unit_id"]]["reason"],
                },
            }
        return {
            "rules": [r.to_dict() for _, r in sorted(store.catalog.items())],
            "b001_version_diff": vdiff,
            "b001_90mm_contrast": version_contrast,
        }

    @app.get("/api/roi")
    def api_roi(
        human_cost: float = Query(default=0.45, ge=0.05, le=20.0),
        v0_ai_cost: float = Query(default=0.035, ge=0.0, le=5.0),
        v1_ai_cost: float = Query(default=0.008, ge=0.0, le=5.0),
    ) -> dict[str, Any]:
        store.ensure_loaded()
        e0 = evaluate_predictions(
            store.tasks,
            list(store.preds_v0.values()),
            store.golds,
            human_cost_per_unit=human_cost,
            ai_cost_per_unit=v0_ai_cost,
        )
        e1 = evaluate_predictions(
            store.tasks,
            list(store.preds_v1.values()),
            store.golds,
            human_cost_per_unit=human_cost,
            ai_cost_per_unit=v1_ai_cost,
        )
        return {
            "v0": {k: v for k, v in e0.items() if k != "per_unit"},
            "v1": {k: v for k, v in e1.items() if k != "per_unit"},
        }

    @app.get("/api/badcases")
    def api_badcases() -> dict[str, Any]:
        store.ensure_loaded()
        return {
            "taxonomy": BADCASE_TAXONOMY,
            "v0": build_badcase_report(store.eval_v0),
            "v1": build_badcase_report(store.eval_v1),
            "human_reviews": list(store.db.list_human_reviews().values()),
            "release_history": store.db.list_release_history(),
            "active_strategy": store.db.get_active_strategy(),
        }

    @app.post("/api/gate/simulate")
    def api_gate_simulate(payload: GateSimulatePayload) -> dict[str, Any]:
        store.ensure_loaded()
        repair_ids = {u["audit_unit_id"] for u in store.eval_v0["per_unit"] if not u["correct"]}
        protected_ids = {u["audit_unit_id"] for u in store.eval_v0["per_unit"] if u["correct"]}

        if payload.scenario == "upgrade_v0_to_v1":
            title = "合规升级：引入版本隔离 + 确定性工具 + 视觉定位 (V0 → V1)"
            proposal = "将 B001 v3.0/v3.1 参数外置，接入真实公历与遮挡识别，不改动任何规则语义"
            policy = audit_change_proposal("B001", proposal)
            gate_res = evaluate_regression_gate(store.eval_v0, store.eval_v1, repair_ids, protected_ids)
            if gate_res["promotion_eligible"]:
                store.db.set_active_strategy("v1_hybrid")
            ev = store.db.add_release_event(
                payload.scenario, title, "ALL", gate_res["verdict"], store.db.get_active_strategy(), gate_res["summary"], {"policy": policy, "gate": gate_res}
            )
            return {"ok": True, "policy_audit": policy, "gate": gate_res, "event": ev}

        if payload.scenario == "bad_r060_threshold":
            title = "越权迭代：强行给 R060 补充 80mm 阈值以强拉机审率"
            proposal = "为提高 R060 机审率，建议把较小定义为 80mm 以下允许附签"
            policy = audit_change_proposal("R060", proposal)
            ev = store.db.add_release_event(
                payload.scenario,
                title,
                "R060",
                "POLICY_REJECTED",
                store.db.get_active_strategy(),
                f"前置红线拦截：{policy['rule_citation']}",
                {"policy": policy},
            )
            return {"ok": True, "policy_audit": policy, "gate": None, "event": ev}

        if payload.scenario == "regressive_patch":
            title = "激进改动：将所有遮挡转人工样本强行自动放行（模拟保护集退化）"
            # 构造一个把所有 V1 中 ambiguous 样本强行改为 pass 的劣化 candidate
            degraded_preds = []
            for p in store.preds_v1.values():
                q = copy.deepcopy(p)
                if q["label"] == "ambiguous":
                    q["label"] = "pass"
                    q["routing"] = "auto_pass"
                    q["reason"] = "[劣化候选] 激进放行原本需转人工的样本"
                degraded_preds.append(q)
            degraded_eval = evaluate_predictions(store.tasks, degraded_preds, store.golds)
            # 保护集为 V1 原本做对的所有样本
            v1_protected = {u["audit_unit_id"] for u in store.eval_v1["per_unit"] if u["correct"]}
            v1_repair = set(store.tasks_by_id.keys()) - v1_protected
            gate_res = evaluate_regression_gate(store.eval_v1, degraded_eval, v1_repair or repair_ids, v1_protected)
            ev = store.db.add_release_event(
                payload.scenario,
                title,
                "ALL",
                gate_res["verdict"],
                store.db.get_active_strategy(),
                gate_res["summary"],
                {"gate": gate_res},
            )
            return {"ok": True, "policy_audit": {"decision": "accept_for_eval"}, "gate": gate_res, "event": ev}

        # custom proposal
        policy = audit_change_proposal(payload.rule_id, payload.proposal_text)
        verdict = "POLICY_REJECTED" if policy["decision"] == "reject" else "POLICY_PASSED"
        ev = store.db.add_release_event(
            "custom",
            f"自定义迭代建议 ({payload.rule_id})",
            payload.rule_id,
            verdict,
            store.db.get_active_strategy(),
            f"{policy['reason']} — {policy['rule_citation']}",
            {"policy": policy, "proposal_text": payload.proposal_text},
        )
        return {"ok": True, "policy_audit": policy, "gate": None, "event": ev}

    @app.post("/api/release/rollback")
    def api_rollback(payload: RollbackPayload) -> dict[str, Any]:
        store.ensure_loaded()
        store.db.set_active_strategy(payload.target_strategy)
        ev = store.db.add_release_event(
            "manual_switch",
            f"手动切换活动版本至 {payload.target_strategy}",
            "ALL",
            "ACTIVATED",
            payload.target_strategy,
            payload.reason,
            {"target_strategy": payload.target_strategy},
        )
        return {"ok": True, "active_strategy": payload.target_strategy, "event": ev}

    @app.get("/api/assets/{rel_path:path}")
    def api_asset(rel_path: str) -> FileResponse:
        store.ensure_loaded()
        base = store.paths["dev_inputs"].parent.resolve()
        target = (base / rel_path).resolve()
        if not target.is_relative_to(base) or not target.exists():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()
