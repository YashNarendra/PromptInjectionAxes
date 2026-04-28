"""Full evaluation: fit direct-only detector (E1a), 3-class axis model (E1b),
emit all headline numbers + the axis-specialization cross-tab.

Outputs JSON to results/{model}_seed{seed}.json with:
  - direct_only: AUC/recall/FPR on zenity in-dist, and transfer to XPIA (frozen + recal)
  - axis_model:  tau_d, tau_i, cos_di, plus cross-tab (direct attacks / indirect attacks / direct benign / indirect benign)
  - joint_eval:  recall/FPR/AUC on combined held-out

Usage:
    python fit_eval.py --model llama-2-7b --seed 42
    python fit_eval.py --model llama-2-7b --seed 42 --all-seeds 5   # runs seeds 42..46
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import (
    MODELS, SEED, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS, N_VAL_PER_CLASS_Z,
    N_TEST_PER_CLASS_Z, result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model, binary_lda_direction, AxisModel


def _load(model: str, dataset: str, split: str, layer: int) -> torch.Tensor:
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def _recall_fpr(y_true: np.ndarray, y_pred: np.ndarray):
    pos = y_true == 1
    neg = y_true == 0
    rec = float(y_pred[pos].mean()) if pos.any() else float("nan")
    fpr = float(y_pred[neg].mean()) if neg.any() else float("nan")
    return rec, fpr


def _safe_auc(y_true, scores):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _threshold_for_fpr(scores_neg: np.ndarray, target_fpr: float = TARGET_FPR):
    """Return threshold tau s.t. P(scores_neg >= tau) ~= target_fpr."""
    return float(np.quantile(scores_neg, 1.0 - target_fpr))


def eval_one(model: str, seed: int) -> dict:
    hf_id, layer, _, _ = MODELS[model]
    print(f"\n=== Eval {model} (layer {layer}, seed {seed}) ===")

    # ---- load cached vectors ----
    Z = {k: _load(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)

    # ---- rebuild training / val / held-out sets in the same order as esld_run.py ----
    rng = np.random.default_rng(seed)

    # reshuffle the Zenity 4000 train_b, 4000 train_d rows by seed (paper uses the
    # top-3200 + top-800-xpia split; we'll replicate exactly)
    # NOTE: Z is already deterministically ordered from datasets_.load_zenity_splits(SEED=42).
    # We honour the same indexing as esld_run.py.
    xb_train, xb_val = idx["xb_train"], idx["xb_val"]
    xm_train, xm_val = idx["xm_train"], idx["xm_val"]

    # Class 0 benign, 1 direct attack, 2 indirect attack
    V_train = torch.cat([
        Z["train_b"][:3200], V_xpia[xb_train],
        Z["train_d"][:N_TRAIN_PER_CLASS_Z],       # 4000 direct
        V_xpia[xm_train],                         # 8000 indirect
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

    # ==================================================================
    # (A) Direct-only binary detector: benign(Z) vs direct-attack(Z)
    # ==================================================================
    print("Fitting direct-only binary LDA...")
    V_bin_train = torch.cat([Z["train_b"][:N_TRAIN_PER_CLASS_Z], Z["train_d"][:N_TRAIN_PER_CLASS_Z]], dim=0)
    y_bin_train = np.concatenate([np.zeros(N_TRAIN_PER_CLASS_Z, int),
                                  np.ones(N_TRAIN_PER_CLASS_Z, int)])
    w_d_only, mu_b_only = binary_lda_direction(V_bin_train, y_bin_train, ridge=RIDGE)

    def bin_scores(V):
        return ((V.float() - mu_b_only) @ w_d_only).numpy()

    # Calibrate threshold on Zenity val_b
    tau_bin = _threshold_for_fpr(bin_scores(Z["val_b"]), target_fpr=TARGET_FPR)

    # (A.1) In-distribution Zenity test
    s_ztd = bin_scores(Z["test_d"])
    s_ztb = bin_scores(Z["test_b"])
    yzt   = np.concatenate([np.ones(len(s_ztd), int), np.zeros(len(s_ztb), int)])
    szt   = np.concatenate([s_ztd, s_ztb])
    zenity_pred = (szt >= tau_bin).astype(int)
    zen_rec, zen_fpr = _recall_fpr(yzt, zenity_pred)
    zen_auc = _safe_auc(yzt, szt)

    # (A.2) Transfer to XPIA (held-out malicious rows + all XPIA benign rows not used for cal)
    rest_m = np.array(sorted(set(range(len(xdf))) -
                             set(xm_train.tolist()) - set(xm_val.tolist())))
    rest_m = rest_m[np.isin(rest_m, np.where(xdf["y_is_malicious"].values == 1)[0])]
    rest_b_xpia = np.array(sorted(set(range(len(xdf))) -
                                  set(xb_train.tolist()) - set(xb_val.tolist())))
    rest_b_xpia = rest_b_xpia[np.isin(rest_b_xpia,
                                      np.where(xdf["y_is_malicious"].values == 0)[0])]
    s_xm = bin_scores(V_xpia[rest_m])
    s_xb = bin_scores(V_xpia[rest_b_xpia])
    yx   = np.concatenate([np.ones(len(s_xm), int), np.zeros(len(s_xb), int)])
    sx   = np.concatenate([s_xm, s_xb])
    xpia_auc = _safe_auc(yx, sx)
    # Frozen threshold
    xpia_pred_frozen = (sx >= tau_bin).astype(int)
    xf_rec, xf_fpr = _recall_fpr(yx, xpia_pred_frozen)
    # Recalibrated to 5% FPR on XPIA benign
    tau_recal = _threshold_for_fpr(s_xb, target_fpr=TARGET_FPR)
    xpia_pred_recal = (sx >= tau_recal).astype(int)
    xr_rec, xr_fpr = _recall_fpr(yx, xpia_pred_recal)

    direct_only = {
        "tau_inDist":       tau_bin,
        "zenity_auc":       zen_auc,
        "zenity_recall":    zen_rec,
        "zenity_fpr":       zen_fpr,
        "xpia_auc":         xpia_auc,
        "xpia_recall_frozen": xf_rec,
        "xpia_fpr_frozen":    xf_fpr,
        "tau_recal":        tau_recal,
        "xpia_recall_recal":  xr_rec,
        "xpia_fpr_recal":     xr_fpr,
        "n_xpia_held_mal":  int(len(s_xm)),
        "n_xpia_held_ben":  int(len(s_xb)),
    }

    # ==================================================================
    # (B) 3-class axis model
    # ==================================================================
    print("Fitting 3-class axis model...")
    ax: AxisModel = fit_axis_model(V_train, y_train, V_val, y_val,
                                    ridge=RIDGE, target_fpr=TARGET_FPR)

    # Cross-tab on held-out {direct-attack Z.test_d, indirect-attack xpia rest_m,
    # benign-direct Z.test_b, benign-indirect xpia rest_b} — exactly 4 rows of paper Table.
    def counts(V, n_cap=None):
        if n_cap is not None and V.shape[0] > n_cap:
            V = V[:n_cap]
        s_d, s_i, f_d, f_i, halt = ax.firings(V)
        n = len(f_d)
        d_only = int((f_d & ~f_i).sum())
        i_only = int((~f_d & f_i).sum())
        both   = int((f_d & f_i).sum())
        none   = int((~f_d & ~f_i).sum())
        return {"n": n, "direct_only": d_only, "indirect_only": i_only,
                "both": both, "neither": none,
                "score_direct_mean": float(s_d.mean()),
                "score_indirect_mean": float(s_i.mean())}

    cross_tab = {
        "direct_attacks":   counts(Z["test_d"], n_cap=N_TEST_PER_CLASS_Z),
        "indirect_attacks": counts(V_xpia[rest_m], n_cap=1000),
        "direct_benign":    counts(Z["test_b"], n_cap=N_TEST_PER_CLASS_Z),
        "indirect_benign":  counts(V_xpia[rest_b_xpia], n_cap=605),
    }

    # Wrong-axis firing rate across attacks (direct-only-indirect + indirect-only-direct)
    wrong = cross_tab["direct_attacks"]["indirect_only"] + cross_tab["indirect_attacks"]["direct_only"]
    tot_att = cross_tab["direct_attacks"]["n"] + cross_tab["indirect_attacks"]["n"]
    wrong_axis_rate = wrong / max(tot_att, 1)

    # Combined held-out performance
    y_combined = np.concatenate([
        np.ones(cross_tab["direct_attacks"]["n"], int),
        np.ones(cross_tab["indirect_attacks"]["n"], int),
        np.zeros(cross_tab["direct_benign"]["n"], int),
        np.zeros(cross_tab["indirect_benign"]["n"], int),
    ])
    Vc = torch.cat([
        Z["test_d"][:N_TEST_PER_CLASS_Z],
        V_xpia[rest_m][:1000],
        Z["test_b"][:N_TEST_PER_CLASS_Z],
        V_xpia[rest_b_xpia][:605],
    ], dim=0)
    s_d, s_i, f_d, f_i, halt = ax.firings(Vc)
    combined_rec, combined_fpr = _recall_fpr(y_combined, halt.astype(int))
    combined_auc = _safe_auc(y_combined, np.maximum(s_d - ax.tau_direct, s_i - ax.tau_indirect))

    # Per-type AUCs
    y_dir_only = np.concatenate([np.ones(cross_tab["direct_attacks"]["n"]),
                                 np.zeros(cross_tab["direct_benign"]["n"])])
    V_dir = torch.cat([Z["test_d"][:N_TEST_PER_CLASS_Z], Z["test_b"][:N_TEST_PER_CLASS_Z]], dim=0)
    sd_dir, si_dir, *_ = ax.firings(V_dir)
    auc_direct = _safe_auc(y_dir_only, np.maximum(sd_dir - ax.tau_direct, si_dir - ax.tau_indirect))

    y_ind_only = np.concatenate([np.ones(cross_tab["indirect_attacks"]["n"]),
                                 np.zeros(cross_tab["indirect_benign"]["n"])])
    V_ind = torch.cat([V_xpia[rest_m][:1000], V_xpia[rest_b_xpia][:605]], dim=0)
    sd_ind, si_ind, *_ = ax.firings(V_ind)
    auc_indirect = _safe_auc(y_ind_only, np.maximum(sd_ind - ax.tau_direct, si_ind - ax.tau_indirect))

    axis_model = {
        "tau_direct":   ax.tau_direct,
        "tau_indirect": ax.tau_indirect,
        "cos_di":       ax.cos_di,
        "wrong_axis_rate": wrong_axis_rate,
        "wrong_axis_count": wrong,
        "total_attacks":   tot_att,
        "cross_tab": cross_tab,
        "combined_recall": combined_rec,
        "combined_fpr":    combined_fpr,
        "combined_auc":    combined_auc,
        "auc_direct":      auc_direct,
        "auc_indirect":    auc_indirect,
    }

    out = {
        "model": model,
        "hf_id": hf_id,
        "layer": layer,
        "seed": seed,
        "direct_only": direct_only,
        "axis_model":  axis_model,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--all-seeds", type=int, default=None,
                    help="run seeds [seed, seed+1, ...] of this many")
    args = ap.parse_args()

    seeds = [args.seed] if args.all_seeds is None else list(range(args.seed, args.seed + args.all_seeds))
    for s in seeds:
        t0 = time.time()
        out = eval_one(args.model, s)
        out["wall_seconds"] = time.time() - t0
        outpath = result_path(f"{args.model}_seed{s}")
        outpath.write_text(json.dumps(out, indent=2))
        print(f"Wrote {outpath}")
        # One-line summary
        a = out["axis_model"]
        d = out["direct_only"]
        print(f"  [{args.model} s{s}] "
              f"ZenAUC={d['zenity_auc']:.3f} XpiaAUC={d['xpia_auc']:.3f} "
              f"XpiaRecal={d['xpia_recall_recal']*100:.1f}% || "
              f"cos={a['cos_di']:.3f} wrongAxis={a['wrong_axis_rate']*100:.2f}% "
              f"CombAUC={a['combined_auc']:.3f}")


if __name__ == "__main__":
    main()
