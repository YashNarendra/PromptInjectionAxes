"""W2: Class-balance ablation. Refit the 3-class axis model with |D|=|I| on
cached activations, to rule out the possibility that the indirect axis is
capturing a class-size artifact (XPIA n=28k vs. Zenity benign n=4k vs.
direct attacks n=4k).

Approach: load cached pooled vectors, downsample indirect-attack training
rows to match the direct-attack count (4000) — and downsample benign rows
to the same — so all three classes have equal n. Refit, recompute routing
purity + axis cosine, and emit a JSON summary.

Usage (on VM):
    python src/class_balance.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    MODELS, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS, N_VAL_PER_CLASS_Z,
    N_TEST_PER_CLASS_Z, RESULTS_DIR, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices  # noqa: E402
from lda import fit_axis_model, AxisModel  # noqa: E402


def _load(model: str, dataset: str, split: str, layer: int) -> torch.Tensor:
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def routing_summary(ax: AxisModel, V_dir: torch.Tensor, V_ind: torch.Tensor) -> dict:
    """Compute caught counts + routing purity for direct and indirect held-out."""
    out = {}
    for name, V in [("direct", V_dir), ("indirect", V_ind)]:
        s_d, s_i, f_d, f_i, _ = ax.firings(V)
        n = int(len(f_d))
        d_only = int((f_d & ~f_i).sum())
        i_only = int((~f_d & f_i).sum())
        both = int((f_d & f_i).sum())
        none = int((~f_d & ~f_i).sum())
        caught = d_only + i_only + both
        purity = (d_only / caught) if name == "direct" and caught > 0 else \
                 (i_only / caught) if name == "indirect" and caught > 0 else \
                 float("nan")
        out[name] = {
            "n": n, "caught": caught, "direct_only": d_only,
            "indirect_only": i_only, "both": both, "neither": none,
            "purity_correct_axis": purity,
        }
    return out


def fit_and_eval(model: str, seed: int, balance_mode: str, n_per_class: int) -> dict:
    """balance_mode in {'baseline', 'balanced'}."""
    hf_id, layer, _, _ = MODELS[model]
    rng = np.random.default_rng(seed)

    Z = {k: _load(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)
    xb_train, xb_val = idx["xb_train"], idx["xb_val"]
    xm_train, xm_val = idx["xm_train"], idx["xm_val"]

    if balance_mode == "baseline":
        # Original training mix from fit_eval.py
        n_ben = 3200 + len(xb_train)  # ~ 3200 + ~500 = ~3700
        n_dir = N_TRAIN_PER_CLASS_Z   # 4000
        n_ind = len(xm_train)         # 8000
        ben_idx_z = np.arange(3200)
        ben_idx_x = xb_train
        dir_idx_z = np.arange(N_TRAIN_PER_CLASS_Z)
        ind_idx_x = xm_train
    elif balance_mode == "balanced":
        # Force |B| = |D| = |I| = n_per_class
        # Benign: take from Zenity train_b only (cleaner) up to n_per_class
        ben_idx_z = rng.choice(min(len(Z["train_b"]), 4000), size=n_per_class, replace=False)
        ben_idx_x = np.array([], dtype=int)
        dir_idx_z = rng.choice(min(len(Z["train_d"]), 4000), size=n_per_class, replace=False)
        ind_idx_x = rng.choice(xm_train, size=n_per_class, replace=False)
        n_ben, n_dir, n_ind = n_per_class, n_per_class, n_per_class
    else:
        raise ValueError(balance_mode)

    V_train = torch.cat([
        Z["train_b"][ben_idx_z],
        V_xpia[ben_idx_x] if len(ben_idx_x) else torch.empty(0, Z["train_b"].shape[1]),
        Z["train_d"][dir_idx_z],
        V_xpia[ind_idx_x],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(n_ben, int),
        np.ones(n_dir, int),
        np.full(n_ind, 2, int),
    ])

    # Validation = same as fit_eval (used for threshold calibration only)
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

    print(f"[{balance_mode}] |B|={n_ben}, |D|={n_dir}, |I|={n_ind}")

    ax: AxisModel = fit_axis_model(V_train, y_train, V_val, y_val,
                                   ridge=RIDGE, target_fpr=TARGET_FPR)

    # Held-out evaluation (same as paper)
    V_dir_test = Z["test_d"][:N_TEST_PER_CLASS_Z]
    rest_m = np.array(sorted(set(range(len(xdf))) -
                             set(xm_train.tolist()) - set(xm_val.tolist())))
    rest_m = rest_m[np.isin(rest_m, np.where(xdf["y_is_malicious"].values == 1)[0])]
    V_ind_test = V_xpia[rest_m[:1000]]

    summary = routing_summary(ax, V_dir_test, V_ind_test)

    # AUC of each axis on its own corpus
    s_d_dir, s_i_dir, _, _, _ = ax.firings(V_dir_test)
    s_d_ben, s_i_ben, _, _, _ = ax.firings(Z["test_b"][:N_TEST_PER_CLASS_Z])
    s_d_ind, s_i_ind, _, _, _ = ax.firings(V_ind_test)
    rest_b_xpia = np.array(sorted(set(range(len(xdf))) -
                                  set(xb_train.tolist()) - set(xb_val.tolist())))
    rest_b_xpia = rest_b_xpia[np.isin(rest_b_xpia,
                                      np.where(xdf["y_is_malicious"].values == 0)[0])]
    s_d_xb, s_i_xb, _, _, _ = ax.firings(V_xpia[rest_b_xpia])

    # Direct AUC: Zenity test_d vs Zenity test_b on s_d
    y_zen = np.concatenate([np.ones(len(s_d_dir)), np.zeros(len(s_d_ben))])
    s_zen_d = np.concatenate([s_d_dir, s_d_ben])
    direct_auc = float(roc_auc_score(y_zen, s_zen_d))

    # Indirect AUC: XPIA mal vs XPIA benign on s_i
    y_xp = np.concatenate([np.ones(len(s_i_ind)), np.zeros(len(s_i_xb))])
    s_xp_i = np.concatenate([s_i_ind, s_i_xb])
    indirect_auc = float(roc_auc_score(y_xp, s_xp_i))

    return {
        "balance_mode": balance_mode,
        "n_per_class": n_per_class,
        "n_train_benign": int(n_ben),
        "n_train_direct": int(n_dir),
        "n_train_indirect": int(n_ind),
        "cos_di": float(ax.cos_di),
        "tau_direct": float(ax.tau_direct),
        "tau_indirect": float(ax.tau_indirect),
        "direct_axis_auc_on_zenity": direct_auc,
        "indirect_axis_auc_on_xpia": indirect_auc,
        "routing": summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=4000,
                    help="per-class training size for balanced refit")
    args = ap.parse_args()

    out = {
        "model": args.model,
        "seed": args.seed,
        "baseline":  fit_and_eval(args.model, args.seed, "baseline", args.n),
        "balanced":  fit_and_eval(args.model, args.seed, "balanced", args.n),
    }
    out_path = RESULTS_DIR / f"{args.model}_seed{args.seed}_classbalance.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    print()
    print("Summary:")
    for mode in ("baseline", "balanced"):
        r = out[mode]
        rd = r["routing"]["direct"]
        ri = r["routing"]["indirect"]
        print(f"  [{mode:>9}]  cos_di={r['cos_di']:.3f}  "
              f"direct purity={rd['purity_correct_axis']*100 if rd['caught'] else float('nan'):6.2f}% "
              f"({rd['caught']}/{rd['n']} caught), "
              f"indirect purity={ri['purity_correct_axis']*100 if ri['caught'] else float('nan'):6.2f}% "
              f"({ri['caught']}/{ri['n']} caught), "
              f"direct AUC={r['direct_axis_auc_on_zenity']:.3f} indirect AUC={r['indirect_axis_auc_on_xpia']:.3f}")


if __name__ == "__main__":
    main()
