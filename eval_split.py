"""Step 3 组级无泄漏数据集切分工具（生成冻结清单 eval/split.json）。

防泄漏原则：
1. B001 的 20 条由 10 对 v3.0/v3.1 同场景孪生变体构成（相同 case_name），
   必须以 (rule_id, case_name) 为最小原子组，整组划入 dev 或 protection，严禁跨侧拆分。
2. R050 区分文本配对与视觉矩阵两个子族，其余进阶规则按 (rule_id, case_name) 成组。
3. 使用固定随机种子做确定性分组分层抽样，不人工挑选保护集样本。
4. 输出的 eval/split.json 仅保存 audit_unit_id、分组键、规则版本与材料文件 SHA-256，
   不包含任何 O2 图像、参考标签或规则原文，可安全提交进 Git 作为不可篡改存证。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_INPUTS = Path("data/o2_public/03_公开开发集/inputs/audit_inputs.jsonl")
DEFAULT_GOLD = Path("data/o2_public/03_公开开发集/references/audit_gold.jsonl")
DEFAULT_OUT = Path("eval/split.json")
SPLIT_SEED = 202604


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_atomic_groups(
    inputs: list[dict[str, Any]],
    golds: list[dict[str, Any]],
    inputs_dir: Path,
) -> list[dict[str, Any]]:
    """将样本按 (rule_id, case_name) 聚合成原子组，防止孪生变体跨侧泄漏。"""
    input_by_id = {row["audit_unit_id"]: row for row in inputs}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for g in golds:
        uid = g["audit_unit_id"]
        if uid not in input_by_id:
            raise ValueError(f"Missing input for {uid}")
        key = (g["rule_id"], g["case_name"])
        grouped[key].append(g)

    groups: list[dict[str, Any]] = []
    for (rule_id, case_name), members in sorted(grouped.items()):
        members_sorted = sorted(members, key=lambda x: (x["rule_version"], x["audit_unit_id"]))
        unit_entries = []
        for m in members_sorted:
            uid = m["audit_unit_id"]
            inp = input_by_id[uid]
            mat_hashes = {}
            for mat in inp.get("materials", []):
                rel = mat["relative_path"]
                mat_hashes[mat["material_id"]] = _sha256_file(inputs_dir / rel)
            unit_entries.append(
                {
                    "audit_unit_id": uid,
                    "rule_id": m["rule_id"],
                    "rule_version": str(m["rule_version"]),
                    "material_sha256": mat_hashes,
                    "_label": m["label"],
                    "_case_group": m["case_group"],
                }
            )
        is_matrix = any("MATRIX" in u["_case_group"] for u in unit_entries)
        stratum = f"{rule_id}:matrix" if is_matrix else rule_id
        groups.append(
            {
                "group_id": hashlib.sha256(f"{rule_id}::{case_name}".encode("utf-8")).hexdigest()[:12],
                "rule_id": rule_id,
                "stratum": stratum,
                "size": len(unit_entries),
                "labels": sorted({u["_label"] for u in unit_entries}),
                "units": unit_entries,
            }
        )
    return groups


def stratified_group_split(
    groups: list[dict[str, Any]],
    seed: int = SPLIT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按规则族分层整组切分，目标 dev=44 / protection=20，且保护集覆盖所有规则族与三类标签。"""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in groups:
        by_stratum[g["stratum"]].append(g)

    # 每个分层划入 protection 的原子组数：
    # B001: 3组(6条); R050: 文本1组 + 矩阵1组 (2条); 其余9条进阶规则各抽1组(9条) + 额外3条规则各+1组(3条) = 20条
    adv_strata = sorted(k for k in by_stratum if k not in ("B001", "R050", "R050:matrix"))
    extra_three = set(rng.sample(adv_strata, 3))

    dev_groups: list[dict[str, Any]] = []
    prot_groups: list[dict[str, Any]] = []

    for stratum in sorted(by_stratum):
        pool = list(by_stratum[stratum])
        rng.shuffle(pool)
        if stratum == "B001":
            # 抽 3 组（6 条），确保包含至少 1 组含 ambiguous、1 组含 pass、1 组含 reject
            amb_pool = [g for g in pool if "ambiguous" in g["labels"]]
            non_amb = [g for g in pool if "ambiguous" not in g["labels"]]
            chosen = [amb_pool[0]]
            rem = amb_pool[1:] + non_amb
            # 尽量选出 pass 组与 reject/混合组
            pass_only = [g for g in rem if g["labels"] == ["pass"]]
            other = [g for g in rem if g["labels"] != ["pass"]]
            chosen.append(pass_only[0])
            chosen.append(other[0])
            chosen_ids = {g["group_id"] for g in chosen}
        elif stratum in ("R050", "R050:matrix"):
            chosen_ids = {pool[0]["group_id"]}
        else:
            k = 2 if stratum in extra_three else 1
            chosen_ids = {g["group_id"] for g in pool[:k]}

        for g in pool:
            if g["group_id"] in chosen_ids:
                prot_groups.append(g)
            else:
                dev_groups.append(g)

    return dev_groups, prot_groups


def verify_no_group_leakage(dev_groups: list[dict[str, Any]], prot_groups: list[dict[str, Any]]) -> None:
    """校验零组跨侧、零 unit 重复、零图片文件 SHA-256 跨侧共享。"""
    dev_gids = {g["group_id"] for g in dev_groups}
    prot_gids = {g["group_id"] for g in prot_groups}
    assert dev_gids.isdisjoint(prot_gids), "Atomic group leaked across dev and protection!"

    dev_uids = {u["audit_unit_id"] for g in dev_groups for u in g["units"]}
    prot_uids = {u["audit_unit_id"] for g in prot_groups for u in g["units"]}
    assert dev_uids.isdisjoint(prot_uids), "Unit ID leaked across dev and protection!"

    dev_hashes = {h for g in dev_groups for u in g["units"] for h in u["material_sha256"].values()}
    prot_hashes = {h for g in prot_groups for u in g["units"] for h in u["material_sha256"].values()}
    assert dev_hashes.isdisjoint(prot_hashes), "Image SHA-256 leaked across dev and protection!"


def create_frozen_split(
    inputs_path: Path = DEFAULT_INPUTS,
    gold_path: Path = DEFAULT_GOLD,
    out_path: Path = DEFAULT_OUT,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    inputs = [json.loads(line) for line in inputs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    golds = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = build_atomic_groups(inputs, golds, inputs_path.parent)
    dev_groups, prot_groups = stratified_group_split(groups, seed=seed)
    verify_no_group_leakage(dev_groups, prot_groups)

    def _summarize(gs: list[dict[str, Any]]) -> dict[str, Any]:
        labels = Counter(u["_label"] for g in gs for u in g["units"])
        rules = Counter(u["rule_id"] for g in gs for u in g["units"])
        return {
            "num_groups": len(gs),
            "num_units": sum(g["size"] for g in gs),
            "label_counts": dict(sorted(labels.items())),
            "rule_counts": dict(sorted(rules.items())),
        }

    def _strip_private(gs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clean = []
        for g in sorted(gs, key=lambda x: (x["stratum"], x["group_id"])):
            clean.append(
                {
                    "group_id": g["group_id"],
                    "rule_id": g["rule_id"],
                    "stratum": g["stratum"],
                    "units": [
                        {
                            "audit_unit_id": u["audit_unit_id"],
                            "rule_id": u["rule_id"],
                            "rule_version": u["rule_version"],
                            "material_sha256": u["material_sha256"],
                        }
                        for u in g["units"]
                    ],
                }
            )
        return clean

    payload = {
        "schema_version": "1.0",
        "split_policy": "atomic_group_by_rule_and_case_name_stratified",
        "seed": seed,
        "protection_usage_policy": "one_shot_frozen_final_evaluation_only",
        "leakage_checks": {
            "atomic_group_disjoint": True,
            "unit_id_disjoint": True,
            "image_sha256_disjoint": True,
        },
        "summary": {
            "total_units": len(golds),
            "total_atomic_groups": len(groups),
            "dev": _summarize(dev_groups),
            "protection": _summarize(prot_groups),
        },
        "dev_groups": _strip_private(dev_groups),
        "protection_groups": _strip_private(prot_groups),
    }
    manifest_digest = hashlib.sha256(
        json.dumps(
            {"dev": payload["dev_groups"], "protection": payload["protection_groups"]},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    payload["manifest_sha256"] = manifest_digest

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def load_split_ids(split_path: Path = DEFAULT_OUT) -> tuple[set[str], set[str]]:
    data = json.loads(split_path.read_text(encoding="utf-8"))
    dev_ids = {u["audit_unit_id"] for g in data["dev_groups"] for u in g["units"]}
    prot_ids = {u["audit_unit_id"] for g in data["protection_groups"] for u in g["units"]}
    return dev_ids, prot_ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="生成冻结的组级无泄漏 dev/protection 拆分清单")
    p.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    p.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = p.parse_args()
    res = create_frozen_split(args.inputs, args.gold, args.out, args.seed)
    print(json.dumps({"manifest_sha256": res["manifest_sha256"], "summary": res["summary"]}, ensure_ascii=False, indent=2))
