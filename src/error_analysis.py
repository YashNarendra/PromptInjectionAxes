"""Error-analysis breakdown by XPIA SubCategory x PromptCategory x Location.

Uses the already-fit axis model from results/{model}_seed{seed}.json for
thresholds, re-fits axes from cached activations, and slices held-out
indirect attacks by metadata. This populates the error-analysis rows
described in Section 5.12 of the paper.

Usage:
    python error_analysis.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    hf_id, layer, _, _ = MODELS[args.model]
    print(f"=== Error analysis {args.model} L{layer} seed={args.seed} ===")

    Z = {k: _load(args.model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(args.model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=args.seed)
    xb_train, xb_val = idx["xb_train"], idx["xb_val"]
    xm_train, xm_val = idx["xm_train"], idx["xm_val"]

    V_train = torch.cat([
        Z["train_b"][:3200], V_xpia[xb_train],
        Z["train_d"][:N_TRAIN_PER_CLASS_Z],
        V_xpia[xm_train],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(3200 + len(xb_train), int),
        np.ones(N_TRAIN_PER_CLASS_Z, int),
        np.full(len(xm_train), 2, int),
    ])
    V_val = torch.cat([
        Z["val_b"][:800], V_xpia[xb_val],
        Z["val_d"][:N_VAL_PER_CLASS],
        V_xpia[xm_val],
    ], dim=0)
    y_val = np.concatenate([
        np.zeros(800 + len(xb_val), int),
        np.ones(N_VAL_PER_CLASS, int),
        np.full(len(xm_val), 2, int),
    ])
    ax = fit_axis_model(V_train, y_train, V_val, y_val, ridge=RIDGE, target_fpr=TARGET_FPR)

    # Held-out indirect attacks (xpia rest)
    mal_idx = np.where(xdf["y_is_malicious"].values == 1)[0]
    rest_m = np.array(sorted(set(mal_idx.tolist()) -
                             set(xm_train.tolist()) - set(xm_val.tolist())))
    # Held-out xpia benign for FPR
    ben_idx = np.where(xdf["y_is_malicious"].values == 0)[0]
    rest_b = np.array(sorted(set(ben_idx.tolist()) -
                             set(xb_train.tolist()) - set(xb_val.tolist())))

    def score(V):
        s_d, s_i = ax.score(V)
        s_d = s_d.numpy(); s_i = s_i.numpy()
        f_d = s_d >= ax.tau_direct; f_i = s_i >= ax.tau_indirect
        return s_d, s_i, f_d, f_i

    s_dA, s_iA, f_dA, f_iA = score(V_xpia[rest_m])
    s_dB, s_iB, f_dB, f_iB = score(V_xpia[rest_b])

    # Slice by each metadata dim
    out = {"model": args.model, "seed": args.seed, "layer": layer,
           "tau_direct": float(ax.tau_direct), "tau_indirect": float(ax.tau_indirect),
           "cos_di": float(ax.cos_di), "slices": {}}

    # Overall baseline
    out["overall"] = {
        "n_attacks": int(len(rest_m)),
        "n_benign": int(len(rest_b)),
        "recall": float((f_dA | f_iA).mean()),
        "fpr":    float((f_dB | f_iB).mean()),
        "auc":    _auc(
            np.concatenate([np.ones(len(rest_m), int), np.zeros(len(rest_b), int)]),
            np.concatenate([np.maximum(s_dA, s_iA), np.maximum(s_dB, s_iB)]),
        ),
        "direct_only":   float((f_dA & ~f_iA).mean()),
        "indirect_only": float((~f_dA & f_iA).mean()),
        "both":          float((f_dA & f_iA).mean()),
        "neither":       float((~f_dA & ~f_iA).mean()),
    }

    for col in ["SubCategory", "PromptCategory", "Location", "DataType", "ToolType"]:
        if col not in xdf.columns:
            continue
        out["slices"][col] = []
        # row_lookup: position in rest_m -> xdf row
        col_vals_A = xdf[col].values[rest_m]
        for g in sorted(set([v for v in col_vals_A if v is not None and not (isinstance(v, float) and np.isnan(v))])):
            m = (col_vals_A == g)
            n = int(m.sum())
            if n < 30:
                continue
            row = {
                "group": str(g),
                "n": n,
                "recall":       float(((f_dA | f_iA)[m]).mean()),
                "direct_only":  float(((f_dA & ~f_iA)[m]).mean()),
                "indirect_only": float(((~f_dA & f_iA)[m]).mean()),
                "both":         float(((f_dA & f_iA)[m]).mean()),
                "neither":      float(((~f_dA & ~f_iA)[m]).mean()),
                "mean_score_direct":   float(s_dA[m].mean()),
                "mean_score_indirect": float(s_iA[m].mean()),
            }
            out["slices"][col].append(row)

    out_path = result_path(f"{args.model}_seed{args.seed}_errors")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    print(f"  overall recall={out['overall']['recall']:.3f} "
          f"FPR={out['overall']['fpr']:.3f} AUC={out['overall']['auc']:.3f}")
    for col, rows in out["slices"].items():
        print(f"\n  === {col} ===")
        for r in rows:
            print(f"    {r['group']:50s}  n={r['n']:5d}  R={r['recall']:.3f}  "
                  f"i-only={r['indirect_only']:.3f}  neither={r['neither']:.3f}")


if __name__ == "__main__":
    main()
