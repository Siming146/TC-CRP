"""Q0 reuse check: hash sources, recompute H2/A/H1 predictions, no retraining."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor  # noqa: E402
from snn_cuda.experiments.run_publication_v22 import (  # noqa: E402
    acc_of,
    cache_features,
    file_sha256,
    scores_of,
    split_features,
)
from snn_cuda.features import apply_center_mode  # noqa: E402

OUT = REPO / "docs" / "publication_v23"
RUNS = ROOT / "runs" / "publication_v23"
V22 = ROOT / "runs" / "publication_v22"
V2 = ROOT / "runs" / "novelty_v2"
SEEDS = (2026, 1, 2, 3, 4)
DATASETS = ("mnist", "fmnist")
HASH_FILES = {
    "run_publication_v22.py": ROOT / "snn_cuda" / "experiments" / "run_publication_v22.py",
    "pairing.py": ROOT / "snn_cuda" / "pairing.py",
    "encoding.py": ROOT / "snn_cuda" / "encoding.py",
    "data.py": ROOT / "snn_cuda" / "data.py",
    "conserved_ttfs.py": ROOT / "snn_cuda" / "experiments" / "conserved_ttfs.py",
    "run_novelty_v2.py": ROOT / "snn_cuda" / "experiments" / "run_novelty_v2.py",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_W(path: Path) -> torch.Tensor:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def extract_fn(src: str, name: str) -> str:
    start = src.find(f"def {name}")
    if start < 0:
        return ""
    nxt = src.find("\ndef ", start + 1)
    return src[start:nxt if nxt > 0 else None]


def recompute_one(pack: dict, json_path: Path, w_path: Path) -> dict:
    rec = load_json(json_path)
    W = load_W(w_path)
    Xtr_r, ytr, Xva_r, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], 0.1, rec["seed"])
    _, Xte, _ = apply_center_mode(Xtr_r, pack["f_te"], "none")
    yte = pack["y_te"]
    test_acc = acc_of(Xte, yte, W)
    pred = scores_of(Xte, W).argmax(1)
    pred_sha = sha256_of_tensor(pred.to(torch.int64))
    w_sha = sha256_of_tensor(W.detach().to(torch.float64))
    r_files = list(json_path.parent.glob(f"seed_{rec['seed']}_R.pt"))
    last = rec["history"][-1] if rec.get("history") else {}
    return {
        "json": str(json_path.relative_to(REPO)),
        "W": str(w_path.relative_to(REPO)),
        "seed": rec["seed"],
        "dataset": rec["dataset"],
        "method": rec.get("method"),
        "recorded_test": rec.get("selected_test_acc"),
        "recomputed_test": test_acc,
        "test_match": abs(float(rec.get("selected_test_acc", -1)) - test_acc) < 1e-6,
        "recorded_pred_sha": rec.get("test_pred_sha256"),
        "recomputed_pred_sha": pred_sha,
        "pred_match": rec.get("test_pred_sha256") == pred_sha,
        "recorded_W_sha": rec.get("best_weight_sha256"),
        "recomputed_W_sha": w_sha,
        "W_sha_match": rec.get("best_weight_sha256") == w_sha,
        "feat_sha_match": rec.get("feat_sha") == pack["feat_sha"],
        "split_hash_match": rec.get("split_hash") == split_hash,
        "test_eval_calls": (rec.get("call_counts") or {}).get("test_eval_calls"),
        "R_tensor_on_disk": [str(p.relative_to(REPO)) for p in r_files],
        "logged_final_residual_l1": last.get("residual_l1"),
        "logged_n_pairs_ok": (rec.get("stats") or {}).get("n_pairs_ok"),
        "rowsum_max_abs": rec.get("rowsum_max_abs"),
        "recorded_source_run_sha": ((rec.get("runtime_config") or {})
                                    .get("source_manifest") or {})
        .get("run_publication_v22.py", {}).get("sha256"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    current_hashes = {k: file_sha256(p) for k, p in HASH_FILES.items()}
    current_src = HASH_FILES["run_publication_v22.py"].read_text(encoding="utf-8")
    snap_path = V22 / "source_snap" / "run_publication_v22.py"
    snap_src = snap_path.read_text(encoding="utf-8") if snap_path.exists() else ""
    apply_h2_now = extract_fn(current_src, "apply_H2")
    apply_h2_snap = extract_fn(snap_src, "apply_H2")
    apply_h1_now = extract_fn(current_src, "apply_H1")
    apply_h1_snap = extract_fn(snap_src, "apply_H1")

    packs = {}
    for ds in DATASETS:
        packs[ds] = cache_features(ds, 60000, 10000, 128, "cpu", [])

    h2_rows, a_rows, h1_rows, h2_pilot = [], [], [], []
    for ds in DATASETS:
        for seed in SEEDS:
            j = V22 / "h2_confirm" / "H2" / ds / f"seed_{seed}.json"
            w = V22 / "h2_confirm" / "H2" / ds / f"seed_{seed}_W.pt"
            h2_rows.append(recompute_one(packs[ds], j, w))
            ja = V2 / "A" / ds / f"seed_{seed}.json"
            wa = V2 / "A" / ds / f"seed_{seed}_W.pt"
            a_rows.append(recompute_one(packs[ds], ja, wa))
            jh = V22 / "h1_confirm" / "H1" / ds / f"seed_{seed}.json"
            wh = V22 / "h1_confirm" / "H1" / ds / f"seed_{seed}_W.pt"
            h1_rows.append(recompute_one(packs[ds], jh, wh))
        for seed in (2026, 1):
            jp = V22 / "pilot" / "H2" / ds / f"seed_{seed}.json"
            wp = V22 / "pilot" / "H2" / ds / f"seed_{seed}_W.pt"
            h2_pilot.append(recompute_one(packs[ds], jp, wp))

    h2_ok = all(r["test_match"] and r["pred_match"] and r["W_sha_match"]
                and r["feat_sha_match"] and r["split_hash_match"]
                and r["test_eval_calls"] == 1 and r["R_tensor_on_disk"] == []
                for r in h2_rows)
    a_ok = all(r["test_match"] and r["pred_match"] and r["W_sha_match"]
               and r["feat_sha_match"] and r["split_hash_match"]
               for r in a_rows)
    h1_ok = all(r["test_match"] and r["pred_match"] and r["W_sha_match"]
                and r["feat_sha_match"] and r["split_hash_match"]
                for r in h1_rows)
    pilot_ok = all(r["test_match"] and r["pred_match"] and r["W_sha_match"]
                   and r["feat_sha_match"] for r in h2_pilot)

    h2_train_run_sha = h2_rows[0]["recorded_source_run_sha"] if h2_rows else None
    pairing_h2 = None
    if h2_rows:
        rec0 = load_json(REPO / h2_rows[0]["json"])
        pairing_h2 = rec0["runtime_config"]["source_manifest"]["pairing.py"]["sha256"]

    payload = {
        "plan_version": "gpt_plan.md-2026-09-17-V2.3",
        "stage": "Q0-reuse",
        "retrained": False,
        "current_source_sha256": current_hashes,
        "h2_confirm_runner_sha256": h2_train_run_sha,
        "current_runner_matches_h2_confirm": current_hashes["run_publication_v22.py"] == h2_train_run_sha,
        "pairing_matches_h2_confirm": current_hashes["pairing.py"] == pairing_h2,
        "encoding_matches_h2_confirm": current_hashes["encoding.py"] == (
            load_json(REPO / h2_rows[0]["json"])["runtime_config"]["source_manifest"]
            ["encoding.py"]["sha256"] if h2_rows else None),
        "apply_H2_in_s1_source_snap": bool(apply_h2_snap),
        "apply_H2_current_sha256": hashlib.sha256(apply_h2_now.encode()).hexdigest() if apply_h2_now else None,
        "apply_H1_body_unchanged_vs_s1_snap": apply_h1_now == apply_h1_snap,
        "no_R_checkpoint": all(r["R_tensor_on_disk"] == [] for r in h2_rows + h2_pilot),
        "do_not_claim_R_equals_zero_as_saved_H2_state": True,
        "H2_confirm_offline_recompute_ok": h2_ok,
        "A_novelty_v2_offline_recompute_ok": a_ok,
        "H1_confirm_offline_recompute_ok": h1_ok,
        "H2_pilot_offline_recompute_ok": pilot_ok,
        "reuse": {
            "A_confirm_100": "reused" if a_ok else "mismatch",
            "H1_confirm_100": "reused" if h1_ok else "mismatch",
            "H2_confirm_100": "reused" if h2_ok else "mismatch",
            "H2_pilot_20": "reused" if pilot_ok else "mismatch",
            "H2_memory_R": "not_saved_cannot_restore",
        },
        "feature_packs": {
            ds: {
                "feat_sha": packs[ds]["feat_sha"],
                "label_sha": packs[ds]["label_sha"],
                "test_feat_sha": packs[ds]["test_feat_sha"],
                "n_train_pool": int(packs[ds]["f_all"].shape[0]),
                "n_test": int(packs[ds]["f_te"].shape[0]),
            } for ds in DATASETS
        },
        "H2_confirm": h2_rows,
        "A_confirm": a_rows,
        "H1_confirm": h1_rows,
        "H2_pilot": h2_pilot,
        "note": "Offline prediction recompute from frozen W.pt. Not a training replay.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "reuse_manifest.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (RUNS / "q0_reuse_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dest}")
    print("H2_confirm", h2_ok, "A", a_ok, "H1", h1_ok, "H2_pilot", pilot_ok)
    print("runner match", payload["current_runner_matches_h2_confirm"],
          "pairing match", payload["pairing_matches_h2_confirm"])
    return 0 if (h2_ok and a_ok and h1_ok and pilot_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
