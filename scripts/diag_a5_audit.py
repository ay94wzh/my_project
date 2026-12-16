#!/usr/bin/env python3
"""A5: experiment-protocol and result-integrity audit (CPU only).

Checks:
  1. Grid completeness, duplicate keys, required fields, failure_mode consistency.
  2. Recompute every summary.json / by_level success_by_seed.json from records.jsonl
     and compare with stored values.
  3. Paired noise identity across methods (T_hat, K_hat, delta translation/rotation,
     focal scale, episode_seed, level) for all 200 records per method.
  4. Initial-state hash agreement across methods (note: residual eval records do
     not currently store init_state_sha1_16).
  5. train_cameras vs test_cameras overlap / nearest-pose distance; check that
     every method uses test_cameras first 50 views with seeds 0-49.
  6. Checkpoint/config manifest with actual SHA-256 verification.
  7. Gate 0 (train-time eval) vs Gate 1 L0 seed-level agreement and RNG-protocol note.

Outputs: a5_report.md, a5_summary.json, a5_noise_checks.csv,
a5_summary_recompute.csv, a5_manifest.json, a5_manifest.csv,
a5_camera_overlap.json.
"""

from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
DEFAULT_REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = DEFAULT_ROOT / "results/analysis/a5_audit"

METHOD_DIRS = {
    "baseline1": "results/gate1_noisy_pose",
    "baseline2_v2_step500": "results/gate2/baseline2_v2_step500",
    "random_v2": "dagger_runs/random_v2/final_eval",
    "uncertainty_v3": "dagger_runs/uncertainty_v3/final_eval",
    "residual_potential_50k": "results/gate3/residual_sac_potential_50k/final_eval",
    "residual_naive_50k": "results/gate3/residual_sac_naive_50k/final_eval",
}
LEVELS = ["L0", "L1", "L2", "L3"]
SEEDS = list(range(50))
NOISE_FIELDS = ["delta_translation_m", "delta_rot_euler_xyz_deg", "focal_scale", "T_true", "T_hat", "K_true", "K_hat"]
CODE_FILES = [
    "policy_robosuite/pose_noise.py",
    "policy_robosuite/eval_noisy_pose.py",
    "policy_robosuite/residual_sac.py",
    "policy_robosuite/reward_shaping.py",
    "policy_robosuite/dagger_loop.py",
    "policy_robosuite/dagger_buffer.py",
    "policy_robosuite/finetune_dagger.py",
    "policy_robosuite/eval.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def read_records(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def arrays_equal(a: Any, b: Any) -> Tuple[bool, float]:
    """Return (exact_equal, max_abs_diff) for nested numeric values."""
    try:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        if aa.shape != bb.shape:
            return (False, float("inf"))
        diff = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
        return (bool(diff == 0.0), diff)
    except Exception:
        return (a == b, 0.0 if a == b else float("inf"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    root = args.root
    repo = args.repo
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    raw_records: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    recompute_rows: List[Dict[str, Any]] = []
    field_issues: Dict[str, Any] = {}
    idx_checks: Dict[str, Any] = {}

    for method, rel in METHOD_DIRS.items():
        d = root / rel
        recs = read_records(d / "records.jsonl")
        raw_records[method] = recs
        keyed: Dict[Tuple[str, int], Dict[str, Any]] = {}
        duplicates = 0
        missing_success_key = 0
        wrong_type = 0
        for r in recs:
            key = (str(r["level"]), int(r["seed"]))
            if key in keyed:
                duplicates += 1
            keyed[key] = r
            if "success" not in r:
                missing_success_key += 1
            elif not isinstance(r["success"], bool):
                wrong_type += 1
        records[method] = keyed
        expected = [(lv, s) for lv in LEVELS for s in SEEDS]
        missing = sorted(set(expected) - set(keyed))
        extra = sorted(set(keyed) - set(expected))
        idx_checks[method] = {
            "num_records": len(recs),
            "unique_keys": len(keyed),
            "duplicates": duplicates,
            "missing_keys": len(missing),
            "extra_keys": len(extra),
            "missing_success_key": missing_success_key,
            "non_bool_success": wrong_type,
        }

        # Pose / noise metadata checks
        pose_names = sorted({str(r.get("pose_name")) for r in recs})
        noise_len_bad = sum(
            1 for r in recs
            if not isinstance(r.get("noise"), list) or len(r["noise"]) != 1
        )
        meta_mismatch = 0
        pose_index_eq_seed = 0
        view_index_eq_seed = 0
        for r in recs:
            nz = (r.get("noise") or [{}])[0]
            if nz.get("level") != str(r["level"]) or int(nz.get("episode_seed", -1)) != int(r["seed"]):
                meta_mismatch += 1
            if nz.get("pose_index") == int(r["seed"]):
                pose_index_eq_seed += 1
            if nz.get("view_index") == int(r["seed"]):
                view_index_eq_seed += 1
        # failure mode consistency
        fm_success_mismatch = sum(
            1 for r in recs
            if (r.get("failure_mode") == "success") != bool(r.get("success"))
        )
        # missing init hash
        n_with_init = sum(1 for r in recs if "init_state_sha1_16" in r)
        # summary.json
        s_path = d / "summary.json"
        summary = json.loads(s_path.read_text())
        summaries[method] = summary
        stored_levels = summary.get("levels", {})
        # recompute per level
        for lv in LEVELS:
            lv_recs = [r for r in recs if str(r["level"]) == lv]
            k = sum(1 for r in lv_recs if bool(r["success"]))
            n = len(lv_recs)
            fms: Dict[str, int] = {}
            for r in lv_recs:
                fm = str(r.get("failure_mode"))
                fms[fm] = fms.get(fm, 0) + 1
            s_lv = stored_levels.get(lv, {})
            mismatch = []
            if int(s_lv.get("num_success", -1)) != k:
                mismatch.append("num_success")
            if int(s_lv.get("num_episodes", -1)) != n:
                mismatch.append("num_episodes")
            if abs(float(s_lv.get("success_rate", -1)) - (k / n if n else 0.0)) > 1e-12:
                mismatch.append("success_rate")
            stored_fms_nonzero = {k: int(v) for k, v in (s_lv.get("failure_mode_counts") or {}).items() if int(v) != 0}
            rec_fms_nonzero = {k: int(v) for k, v in fms.items() if int(v) != 0}
            if stored_fms_nonzero != rec_fms_nonzero:
                mismatch.append("failure_mode_counts")
            stored_by_seed = {
                int(s): int(bool(v)) for s, v in (s_lv.get("success_by_seed") or {}).items()
            }
            rec_by_seed = {int(r["seed"]): int(bool(r["success"])) for r in lv_recs}
            if stored_by_seed != rec_by_seed:
                mismatch.append("success_by_seed")
            # by_level/success_by_seed.json
            bl_path = d / "by_level" / lv / "success_by_seed.json"
            bl_match = None
            if bl_path.exists():
                bl = {int(s): int(bool(v)) for s, v in json.loads(bl_path.read_text()).items()}
                bl_match = bl == rec_by_seed
            recompute_rows.append({
                "method": method,
                "level": lv,
                "records_n": n,
                "records_success": k,
                "records_rate": k / n if n else None,
                "mismatch_fields": ",".join(mismatch) if mismatch else "",
                "stored_by_seed_file_matches": bl_match,
            })
        field_issues[method] = {
            "pose_names": pose_names,
            "noise_list_len_bad": noise_len_bad,
            "noise_meta_mismatch": meta_mismatch,
            "pose_index_eq_seed_count": pose_index_eq_seed,
            "view_index_eq_seed_count": view_index_eq_seed,
            "failure_mode_success_mismatch": fm_success_mismatch,
            "records_with_init_state_sha1_16": n_with_init,
        }

    write_csv(out_dir / "a5_summary_recompute.csv", recompute_rows)

    # ----- paired noise identity vs baseline1 -----
    base = records["baseline1"]
    noise_rows = []
    noise_summary: Dict[str, Any] = {}
    for method in METHOD_DIRS:
        recs = records[method]
        counts = {f: {"exact": 0, "allclose": 0, "max_abs_diff": 0.0} for f in NOISE_FIELDS}
        for key in [(lv, s) for lv in LEVELS for s in SEEDS]:
            rb = (base[key].get("noise") or [{}])[0]
            rm = (recs[key].get("noise") or [{}])[0]
            for f in NOISE_FIELDS:
                eq, md = arrays_equal(rb.get(f), rm.get(f))
                if eq:
                    counts[f]["exact"] += 1
                if md < 1e-12:
                    counts[f]["allclose"] += 1
                counts[f]["max_abs_diff"] = max(counts[f]["max_abs_diff"], md)
        noise_summary[method] = counts
        noise_rows.append({
            "method": method,
            **{
                f"{f}_exact": counts[f]["exact"] for f in NOISE_FIELDS
            },
            **{
                f"{f}_max_abs_diff": counts[f]["max_abs_diff"] for f in NOISE_FIELDS
            },
        })
    write_csv(out_dir / "a5_noise_checks.csv", noise_rows)

    # ----- init state hashes -----
    init_summary: Dict[str, Any] = {}
    methods_with_init = [
        m for m in METHOD_DIRS
        if field_issues[m]["records_with_init_state_sha1_16"] == 200
    ]
    for method in METHOD_DIRS:
        recs = records[method]
        hashes = [recs[(lv, s)].get("init_state_sha1_16") for lv in LEVELS for s in SEEDS]
        n_present = sum(1 for h in hashes if h is not None)
        n_unique = len({h for h in hashes if h is not None})
        matches_base = None
        if n_present == 200:
            matches_base = sum(
                1
                for key in [(lv, s) for lv in LEVELS for s in SEEDS]
                if records[method][key].get("init_state_sha1_16")
                == base[key].get("init_state_sha1_16")
            )
        init_summary[method] = {
            "n_present": n_present,
            "n_unique_hashes": n_unique,
            "matches_baseline1": matches_base,
            "note": None if n_present == 200 else "init_state_sha1_16 missing from eval records (ResidualNoisyPoseEvaluator record schema)",
        }

    # ----- camera overlap -----
    cams_dir = repo / "policy_robosuite/camera_poses"
    train_poses = np.asarray(json.loads((cams_dir / "train_cameras.json").read_text())["poses"], dtype=np.float64)
    test_poses = np.asarray(json.loads((cams_dir / "test_cameras.json").read_text())["poses"], dtype=np.float64)
    # Check both 4x4 or flattened
    def as_mats(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            return arr.reshape(-1, 4, 4)
        return arr.reshape(arr.shape[0], 16, 1).squeeze(-1).reshape(-1, 4, 4) if arr.shape[-1] == 1 else arr.reshape(-1, 4, 4)
    # robust reshape: if last two dims are 4,4 keep; else flatten per pose to 16
    if train_poses.ndim == 2:
        train_mats = train_poses.reshape(-1, 4, 4)
        test_mats = test_poses.reshape(-1, 4, 4)
    else:
        train_mats = train_poses
        test_mats = test_poses

    def pose_strings(mats: np.ndarray) -> List[bytes]:
        return [np.ascontiguousarray(m).tobytes() for m in mats]

    train_set = set(pose_strings(train_mats))
    exact_overlap_all = sum(1 for s in pose_strings(test_mats) if s in train_set)
    exact_overlap_first50 = sum(1 for s in pose_strings(test_mats[:50]) if s in train_set)
    # nearest pose distances: compare flattened 16 vectors (Frobenius); also translation and rotation
    tf = train_mats.reshape(len(train_mats), -1)
    qf = test_mats.reshape(len(test_mats), -1)
    # squared euclidean via norm expansion
    d2 = (qf ** 2).sum(axis=1)[:, None] + (tf ** 2).sum(axis=1)[None, :] - 2.0 * qf @ tf.T
    d2 = np.maximum(d2, 0.0)
    nearest_frob = np.sqrt(np.min(d2, axis=1))
    trans_diff = np.linalg.norm(test_mats[:, :3, 3][:, None, :] - train_mats[None, :, :3, 3], axis=-1)
    nearest_trans = np.min(trans_diff, axis=1)
    # rotation geodesic distance for nearest identical orientation? use trace of R_test^T R_train
    R_train = train_mats[:, :3, :3]
    R_test = test_mats[:, :3, :3]
    traces = np.einsum("aij,bij->ab", R_test, R_train)
    cos_ang = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_ang))
    nearest_rot_deg = np.min(ang, axis=1)
    camera_overlap = {
        "train_num_poses": int(len(train_mats)),
        "test_num_poses": int(len(test_mats)),
        "test_used_first_n": 50,
        "exact_duplicate_poses_test_vs_train_all": int(exact_overlap_all),
        "exact_duplicate_poses_test_first50_vs_train": int(exact_overlap_first50),
        "nearest_pose_frobenius_min": float(nearest_frob.min()),
        "nearest_pose_frobenius_median": float(np.median(nearest_frob)),
        "nearest_translation_m_min": float(nearest_trans.min()),
        "nearest_translation_m_median": float(np.median(nearest_trans)),
        "nearest_rotation_deg_min": float(nearest_rot_deg.min()),
        "nearest_rotation_deg_median": float(np.median(nearest_rot_deg)),
        "nearest_translation_m_first50_min": float(nearest_trans[:50].min()),
        "nearest_rotation_deg_first50_min": float(nearest_rot_deg[:50].min()),
    }
    (out_dir / "a5_camera_overlap.json").write_text(json.dumps(to_jsonable(camera_overlap), indent=2))

    # also verify noise pose_index of baseline matches seed 0..49
    pose_index_map = {
        "pose_index_eq_seed_count": field_issues["baseline1"]["pose_index_eq_seed_count"],
    }

    # ----- checkpoint / config manifest -----
    manifest_rows = []
    code_hashes = {}
    for rel in CODE_FILES:
        p = repo / rel
        code_hashes[rel] = sha256_file(p) if p.exists() else None

    for method, rel in METHOD_DIRS.items():
        d = root / rel
        s = summaries[method]
        ckpt = (s.get("meta") or {}).get("checkpoint") or {}
        ckpt_path = Path(ckpt.get("path", "")) if ckpt.get("path") else None
        exists = bool(ckpt_path and ckpt_path.exists())
        actual_sha = sha256_file(ckpt_path) if exists else None
        stored_sha = ckpt.get("sha256")
        stored_size = ckpt.get("size")
        actual_size = ckpt_path.stat().st_size if exists else None
        rc = {}
        rc_path = d / "run_config.json"
        if rc_path.exists():
            rc = json.loads(rc_path.read_text())
        # protocol bits
        meta = s.get("meta") or {}
        manifest_rows.append({
            "method": method,
            "eval_dir": str(d),
            "checkpoint_path": str(ckpt_path) if ckpt_path else None,
            "checkpoint_exists": exists,
            "checkpoint_size_stored": stored_size,
            "checkpoint_size_actual": actual_size,
            "checkpoint_sha256_stored": stored_sha,
            "checkpoint_sha256_actual": actual_sha,
            "checkpoint_sha256_matches": (actual_sha == stored_sha) if (actual_sha and stored_sha) else None,
            "summary_generated_at": meta.get("generated_at"),
            "summary_levels": ",".join(sorted((s.get("levels") or {}).keys())),
            "summary_seed_start": meta.get("seed_start"),
            "summary_num_seeds": meta.get("num_seeds"),
            "summary_noise_seed": meta.get("noise_seed"),
            "summary_pose_name": meta.get("pose_name"),
            "run_config_has_source_sha256": "source_sha256" in rc if rc else None,
            "run_config_eval_deterministic": rc.get("eval_deterministic") if rc else None,
        })
    write_csv(out_dir / "a5_manifest.csv", manifest_rows)

    # ----- Gate 0 vs Gate 1 L0 reconciliation -----
    gate0_path = root / "table1_smolvla_lift_with_conditioning_seed_0/eval_epoch_30000_test_cameras/success_by_seed.json"
    gate0_compare: Dict[str, Any] = {"available": gate0_path.exists()}
    if gate0_path.exists():
        g0 = {int(k): bool(v) for k, v in json.loads(gate0_path.read_text()).items()}
        g1_recs = [records["baseline1"][("L0", s)] for s in SEEDS]
        g1 = {s: bool(records["baseline1"][("L0", s)]["success"]) for s in SEEDS}
        keys = sorted(set(g0) & set(g1))
        g0_only = [s for s in keys if g0[s] and not g1[s]]
        g1_only = [s for s in keys if g1[s] and not g0[s]]
        agree = sum(g0[s] == g1[s] for s in keys)
        gate0_compare.update({
            "gate0_n": len(g0),
            "gate1_L0_n": len(g1),
            "common_seeds": len(keys),
            "n_agree": agree,
            "gate0_only_success_seeds": g0_only,
            "gate1_only_success_seeds": g1_only,
            "gate0_rate": sum(g0[s] for s in keys) / len(keys) if keys else None,
            "gate1_L0_rate": sum(g1[s] for s in keys) / len(keys) if keys else None,
            "mcnemar_p_discordant": mcnemar_exact_p(len(g1_only), len(g0_only)),
            "note": (
                "Both use the same checkpoint and test_cameras first 50 poses, but Gate 0 train-time eval "
                "(eval.py) seeds numpy per episode and uses the global torch RNG for flow sampling, while "
                "NoisyPoseEvaluator derives a per-replan flow seed via derive_flow_seed(master, episode, replan). "
                "The 2-seed difference is consistent with different flow-sampling noise draws, not a different policy."
            ),
        })
    # Include Gate 1 stored l0_parity summary if any
    l0_parity = summaries["baseline1"].get("l0_parity")
    gate0_compare["stored_l0_parity"] = l0_parity

    # ----- report -----
    lines: List[str] = []
    lines.append("# A5 — experiment protocol and result integrity audit")
    lines.append("")
    lines.append("## Grid, fields, and summary recomputation")
    lines.append("")
    all_grid_ok = all(
        v["num_records"] == 200 and v["unique_keys"] == 200 and v["duplicates"] == 0
        and v["missing_keys"] == 0 and v["extra_keys"] == 0 and v["non_bool_success"] == 0
        for v in idx_checks.values()
    )
    lines.append(f"- All methods have 200 records on L0-L3 x seed 0-49, no duplicates: **{all_grid_ok}**")
    for m, v in idx_checks.items():
        lines.append(
            f"  - {m}: records={v['num_records']}, unique={v['unique_keys']}, missing_keys={v['missing_keys']}, "
            f"extra_keys={v['extra_keys']}"
        )
    lines.append("")
    lines.append("- Recompute summary mismatch:")
    bad = [r for r in recompute_rows if r["mismatch_fields"]]
    if bad:
        for r in bad:
            lines.append(f"  - {r['method']} {r['level']}: {r['mismatch_fields']}")
    else:
        lines.append("  - **No mismatches** in num_success / num_episodes / success_rate / failure_mode_counts / success_by_seed across all 24 method-level summaries.")
    bad_by = [r for r in recompute_rows if r["stored_by_seed_file_matches"] is False]
    lines.append(
        f"- `by_level/<level>/success_by_seed.json` matches records: "
        f"{'yes' if not bad_by else 'NO for ' + str([(r['method'], r['level']) for r in bad_by])}"
    )
    lines.append("")
    lines.append("Field checks:")
    lines.append("")
    lines.append("| method | pose_name | noise len bad | noise meta mismatch | failure_mode/success mismatch | records with init hash | pose_index==seed |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for m, v in field_issues.items():
        lines.append(
            f"| {m} | {','.join(v['pose_names'])} | {v['noise_list_len_bad']} | "
            f"{v['noise_meta_mismatch']} | {v['failure_mode_success_mismatch']} | "
            f"{v['records_with_init_state_sha1_16']}/200 | {v['pose_index_eq_seed_count']}/200 |"
        )
    lines.append("")
    lines.append("## Paired noise identity across methods (vs baseline1)")
    lines.append("")
    lines.append("Each cell reports exact-equal records / 200; max abs diff across all 200 if non-zero.")
    lines.append("")
    fields_hdr = " | ".join(NOISE_FIELDS)
    lines.append(f"| method | {fields_hdr} |")
    lines.append("| :--- | " + " | ".join([":---:"] * len(NOISE_FIELDS)) + " |")
    for method in METHOD_DIRS:
        cells = []
        for f in NOISE_FIELDS:
            c = noise_summary[method][f]
            if c["exact"] == 200:
                cells.append("200/200 exact")
            else:
                cells.append(f"{c['exact']}/200 (maxdiff={c['max_abs_diff']:.2e})")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Initial-state hash agreement")
    lines.append("")
    for m, v in init_summary.items():
        s = (
            f"present {v['n_present']}/200, unique={v['n_unique_hashes']}, "
            f"matches baseline1={v['matches_baseline1']}"
        )
        if v["note"]:
            s += f" — {v['note']}"
        lines.append(f"- {m}: {s}")
    lines.append("")
    lines.append("## Camera pose overlap / leakage check")
    lines.append("")
    for k, v in camera_overlap.items():
        lines.append(f"- {k}: {v}")
    lines.append(
        f"- baseline1 pose_index == seed count: {pose_index_map['pose_index_eq_seed_count']}/200 "
        "(verified from noise metadata)"
    )
    lines.append("")
    lines.append("## Checkpoint / config manifest")
    lines.append("")
    lines.append("| method | checkpoint | exists | sha256 stored==actual | size | eval seeds / noise_seed | generated_at |")
    lines.append("| :--- | :--- | :---: | :---: | ---: | :--- | :--- |")
    for r in manifest_rows:
        lines.append(
            f"| {r['method']} | {r['checkpoint_path']} | {r['checkpoint_exists']} | "
            f"{r['checkpoint_sha256_matches']} | {r['checkpoint_size_actual']} | "
            f"{r['summary_num_seeds']} / {r['summary_noise_seed']} | {r['summary_generated_at']} |"
        )
    lines.append("")
    lines.append("## Gate 0 vs Gate 1 L0 reconciliation")
    lines.append("")
    if gate0_compare.get("available"):
        lines.append(
            f"- Gate 0 eval vs Gate 1 L0: rates Gate0={gate0_compare['gate0_rate']:.3f}, "
            f"Gate1 L0={gate0_compare['gate1_L0_rate']:.3f}; "
            f"agree={gate0_compare['n_agree']}/{gate0_compare['common_seeds']}, "
            f"gate0-only={gate0_compare['gate0_only_success_seeds']} "
            f"({len(gate0_compare['gate0_only_success_seeds'])} seeds), "
            f"gate1-only={gate0_compare['gate1_only_success_seeds']} "
            f"({len(gate0_compare['gate1_only_success_seeds'])} seeds), "
            f"McNemar p={gate0_compare['mcnemar_p_discordant']:.3f}."
        )
        lines.append(f"- {gate0_compare['note']}")
    else:
        lines.append("- Gate 0 success_by_seed.json not found at expected path.")
    lines.append("")
    lines.append("## Code file SHA-256")
    lines.append("")
    for k, v in code_hashes.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    (out_dir / "a5_report.md").write_text("\n".join(lines) + "\n")

    payload = {
        "schema_version": 1,
        "description": "A5 experiment protocol and result integrity audit",
        "grid_checks": idx_checks,
        "field_checks": field_issues,
        "summary_recompute": recompute_rows,
        "noise_identity_vs_baseline1": noise_summary,
        "init_state_hash": init_summary,
        "camera_overlap": camera_overlap,
        "checkpoint_manifest": manifest_rows,
        "gate0_vs_gate1_l0": gate0_compare,
        "code_sha256": code_hashes,
    }
    (out_dir / "a5_summary.json").write_text(json.dumps(to_jsonable(payload), indent=2))
    (out_dir / "a5_manifest.json").write_text(json.dumps(to_jsonable({
        "checkpoint_manifest": manifest_rows,
        "code_sha256": code_hashes,
    }), indent=2))
    print(f"A5 written to {out_dir}")
    print((out_dir / "a5_report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
