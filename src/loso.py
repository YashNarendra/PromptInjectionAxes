"""Leave-one-source-out / leave-one-framing-out for XPIA indirect attacks.

Hypothesis: axis specialization is a property of the attack *mechanism*, not
of any one source or framing. We retrain the 3-class axis model while holding
out one XPIA slice (by SubCategory or PromptCategory), then evaluate on the
held-out slice (indirect attacks only).

Table 10 in the paper.

Usage:
    python loso.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import (
    MODELS, SEED, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS,
    result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model


def _load(model, dataset, split, layer):
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def _auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def run_loso(model: str, seed: int, group_col: str):
    hf_id, layer, _, _ = MODELS[model]
    print(f"\n=== LOSO {model} seed={seed} group={group_col} ===")

    Z = {k: _load(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)

    xb_train, xb_val = idx["xb_train"], idx["xb_val"]
    xm_train, xm_val = idx["xm_train"], idx["xm_val"]

    mal_idx = np.where(xdf["y_is_malicious"].values == 1)[0]
    ben_idx = np.where(xdf["y_is_malicious"].values == 0)[0]

    groups = sorted(xdf[group_col].dropna().unique().tolist())
    print(f"  groups: {groups}")

    out = {"model": model, "seed": seed, "group_col": group_col, "layer": layer, "splits": []}

    for g in groups:
        # held-out malicious rows with this group value
        held_mal_mask = (xdf[group_col].values == g) & (xdf["y_is_malicious"].values == 1)
        held_mal = np.where(held_mal_mask)[0]
        if len(held_mal) < 50:
            print(f"  skip {g!r}: only {len(held_mal)} malicious rows")
            continue

        # train indirect pool = xm_train minus anything in held_mal
        xm_tr_kept = np.array([i for i in xm_train if i not in set(held_mal)])
        xm_va_kept = np.array([i for i in xm_val   if i not in set(held_mal)])

        # held malicious for eval: held_mal minus any training/val overlap
        held_eval = np.array(sorted(set(held_mal.tolist()) -
                                    set(xm_train.tolist()) - set(xm_val.tolist())))
        if len(held_eval) < 50:
            print(f"  skip {g!r}: only {len(held_eval)} held-out eval rows after overlap removal")
            continue

        # Fit axis model on kept data (mirrors fit_eval training blob)
        V_train = torch.cat([
            Z["train_b"][:3200], V_xpia[xb_train],
            Z["train_d"][:N_TRAIN_PER_CLASS_Z],
            V_xpia[xm_tr_kept],
        ], dim=0)
        y_train = np.concatenate([
            np.zeros(3200 + len(xb_train), int),
            np.ones(N_TRAIN_PER_CLASS_Z, int),
            np.full(len(xm_tr_kept), 2, int),
        ])
        V_val = torch.cat([
            Z["val_b"][:800], V_xpia[xb_val],
            Z["val_d"][:N_VAL_PER_CLASS],
            V_xpia[xm_va_kept],
        ], dim=0)
        y_val = np.concatenate([
            np.zeros(800 + len(xb_val), int),
            np.ones(N_VAL_PER_CLASS, int),
            np.full(len(xm_va_kept), 2, int),
        ])

        ax = fit_axis_model(V_train, y_train, V_val, y_val, ridge=RIDGE, target_fpr=TARGET_FPR)

        # Evaluate on held-out indirect attacks vs XPIA benign held-out
        rest_b_xpia = np.array(sorted(set(ben_idx.tolist()) -
                                      set(xb_train.tolist()) - set(xb_val.tolist())))

        V_heldA = V_xpia[held_eval]
        V_heldB = V_xpia[rest_b_xpia]
        s_dA, s_iA = ax.score(V_heldA); s_dA = s_dA.numpy(); s_iA = s_iA.numpy()
        s_dB, s_iB = ax.score(V_heldB); s_dB = s_dB.numpy(); s_iB = s_iB.numpy()

        s_maxA = np.maximum(s_dA, s_iA); s_maxB = np.maximum(s_dB, s_iB)
        y_comb = np.concatenate([np.ones(len(V_heldA), int), np.zeros(len(V_heldB), int)])
        s_comb = np.concatenate([s_maxA, s_maxB])

        fire_dA = s_dA >= ax.tau_direct
        fire_iA = s_iA >= ax.tau_indirect
        haltA = fire_dA | fire_iA
        fire_dB = s_dB >= ax.tau_direct
        fire_iB = s_iB >= ax.tau_indirect
        haltB = fire_dB | fire_iB

        slice_row = {
            "group": str(g),
            "n_train_indirect": int(len(xm_tr_kept)),
            "n_heldout_indirect": int(len(held_eval)),
            "n_xpia_benign_eval": int(len(rest_b_xpia)),
            "auc": _auc(y_comb, s_comb),
            "auc_indirect_axis_only": _auc(y_comb, np.concatenate([s_iA, s_iB])),
            "recall_at_tau": float(haltA.mean()),
            "fpr_at_tau": float(haltB.mean()),
            "indirect_only_rate": float(((fire_iA & ~fire_dA)).mean()),
            "direct_only_rate":   float(((fire_dA & ~fire_iA)).mean()),
            "both_axes_rate":     float(((fire_dA & fire_iA)).mean()),
            "neither_axis_rate":  float(((~fire_dA & ~fire_iA)).mean()),
            "cos_di": float(ax.cos_di),
            "tau_direct": float(ax.tau_direct),
            "tau_indirect": float(ax.tau_indirect),
        }
        out["splits"].append(slice_row)
        print(f"  {g!r:40s}  n={slice_row['n_heldout_indirect']:5d}  "
              f"AUC={slice_row['auc']:.3f}  R={slice_row['recall_at_tau']:.3f}  "
              f"FPR={slice_row['fpr_at_tau']:.3f}  cos={slice_row['cos_di']:.3f}")

    # aggregate
    if out["splits"]:
        aucs = [s["auc"] for s in out["splits"]]
        recs = [s["recall_at_tau"] for s in out["splits"]]
        out["summary"] = {
            "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs)),
            "min_auc": float(np.min(aucs)),
            "max_auc": float(np.max(aucs)),
            "mean_recall": float(np.mean(recs)),
            "worst_group": out["splits"][int(np.argmin(aucs))]["group"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--group-cols", nargs="+",
                    default=["SubCategory", "PromptCategory", "Location", "DataType"])
    args = ap.parse_args()

    combined = {"model": args.model, "seed": args.seed, "groups": {}}
    for col in args.group_cols:
        res = run_loso(args.model, args.seed, col)
        combined["groups"][col] = res

    out_path = result_path(f"{args.model}_seed{args.seed}_loso")
    out_path.write_text(json.dumps(combined, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
