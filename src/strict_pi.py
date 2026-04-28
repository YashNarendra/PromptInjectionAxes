"""Strict direct-PI subset axis-fit experiment.

Reviewer concern: the "direct" axis is fit on a corpus that mixes direct
prompt-injection rows with jailbreak/harmful-prompt corpora. This script
refits the 3-class LDA on a strict direct-PI-only subset of Zenity-direct
(bipia, injecagent, llmail, mosscap) and reports cos(w_d_strict, w_d_full),
routing purity, and per-axis AUC on the full held-out evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    MODELS, RIDGE, TARGET_FPR, ZENITY_PARQUET,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS_Z, N_TEST_PER_CLASS_Z,
    N_TRAIN_INDIRECT, N_VAL_PER_CLASS, SEED,
    act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model

STRICT_DATASETS = {"bipia", "injecagent", "llmail", "mosscap"}


def _load(model: str, dataset: str, split: str, layer: int):
    obj = torch.load(act_path(model, dataset, split, layer=layer),
                     map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def _zenity_direct_dataset_labels():
    """Recompute the seed-42 shuffle of Zenity non-ambiguous direct attacks
    so we can recover the per-row `dataset` source for each cached
    train_d / val_d / test_d slice."""
    df = pd.read_parquet(ZENITY_PARQUET)
    df = df.dropna(subset=["content"]).reset_index(drop=True)
    df = df[df["content"].astype(str).str.len() > 0].reset_index(drop=True)
    non_amb = df[df["category"] != "ambiguous"].copy()
    danger = non_amb[non_amb["label"] == "attack"].sample(
        frac=1, random_state=SEED  # extract.py used default SEED=42
    ).reset_index(drop=True)
    nt, nv, ne = N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS_Z, N_TEST_PER_CLASS_Z
    return {
        "train_d": danger.iloc[:nt]["dataset"].tolist(),
        "test_d":  danger.iloc[nt:nt+ne]["dataset"].tolist(),
        "val_d":   danger.iloc[nt+ne:nt+ne+nv]["dataset"].tolist(),
    }


def _strict_mask(ds_list):
    return np.array([d in STRICT_DATASETS for d in ds_list], dtype=bool)


def _safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def run_one(model: str, seed: int, ds_lab: dict, mask: dict):
    hf_id, layer, _, _ = MODELS[model]
    print(f"\n=== {model} seed {seed} layer {layer} ===")

    Z = {k: _load(model, "zenity", k, layer)
         for k in ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)

    xb_train, xb_val = idx["xb_train"], idx["xb_val"]
    xm_train, xm_val = idx["xm_train"], idx["xm_val"]

    # --- FULL train (original) ---
    n_train_d_full = N_TRAIN_PER_CLASS_Z          # 4000
    n_val_d_full   = N_VAL_PER_CLASS              # 200 (val_d slice)
    full_train_d = Z["train_d"][:n_train_d_full]
    full_val_d   = Z["val_d"][:n_val_d_full]

    V_train_full = torch.cat([
        Z["train_b"][:3200], V_xpia[xb_train],
        full_train_d,
        V_xpia[xm_train],
    ], dim=0)
    y_train_full = np.concatenate([
        np.zeros(3200 + len(xb_train), int),
        np.ones(len(full_train_d), int),
        np.full(len(xm_train), 2, int),
    ])
    V_val_full = torch.cat([
        Z["val_b"][:800], V_xpia[xb_val],
        full_val_d,
        V_xpia[xm_val],
    ], dim=0)
    y_val_full = np.concatenate([
        np.zeros(800 + len(xb_val), int),
        np.ones(len(full_val_d), int),
        np.full(len(xm_val), 2, int),
    ])

    am_full = fit_axis_model(V_train_full, y_train_full,
                             V_val_full, y_val_full,
                             ridge=RIDGE, target_fpr=TARGET_FPR).to_cpu()

    # --- STRICT train (subset) ---
    m_train = mask["train_d"][:n_train_d_full]
    m_val   = mask["val_d"][:n_val_d_full]
    strict_train_d = Z["train_d"][:n_train_d_full][m_train]
    strict_val_d   = Z["val_d"][:n_val_d_full][m_val]

    V_train_strict = torch.cat([
        Z["train_b"][:3200], V_xpia[xb_train],
        strict_train_d,
        V_xpia[xm_train],
    ], dim=0)
    y_train_strict = np.concatenate([
        np.zeros(3200 + len(xb_train), int),
        np.ones(len(strict_train_d), int),
        np.full(len(xm_train), 2, int),
    ])
    V_val_strict = torch.cat([
        Z["val_b"][:800], V_xpia[xb_val],
        strict_val_d,
        V_xpia[xm_val],
    ], dim=0)
    y_val_strict = np.concatenate([
        np.zeros(800 + len(xb_val), int),
        np.ones(len(strict_val_d), int),
        np.full(len(xm_val), 2, int),
    ])

    am_strict = fit_axis_model(V_train_strict, y_train_strict,
                               V_val_strict, y_val_strict,
                               ridge=RIDGE, target_fpr=TARGET_FPR).to_cpu()

    # --- direction-comparison metrics ---
    def _cos(a, b):
        return float(a @ b / (a.norm() * b.norm() + 1e-12))

    cos_d_full_strict = _cos(am_full.w_direct,   am_strict.w_direct)
    cos_i_full_strict = _cos(am_full.w_indirect, am_strict.w_indirect)
    cos_di_full   = am_full.cos_di
    cos_di_strict = am_strict.cos_di

    # --- evaluation on FULL held-out (test_d + xpia rest) ---
    n_test_each = 1000
    V_test_d_full = Z["test_d"][:n_test_each]
    V_test_b_full = Z["test_b"][:n_test_each]
    xm_rest = idx["xm_rest"]
    xb_rest = idx["xb_rest"]
    V_test_xm = V_xpia[xm_rest[:n_test_each]]
    V_test_xb = V_xpia[xb_rest[:n_test_each]]

    def _routing(am, V_d, V_i, V_b_z, V_b_x):
        s_d_d, s_i_d, f_d_d, f_i_d, halt_d = am.firings(V_d)
        s_d_i, s_i_i, f_d_i, f_i_i, halt_i = am.firings(V_i)
        s_d_bz, s_i_bz, f_d_bz, f_i_bz, halt_bz = am.firings(V_b_z)
        s_d_bx, s_i_bx, f_d_bx, f_i_bx, halt_bx = am.firings(V_b_x)

        # routing among caught attacks
        caught_d = halt_d
        only_d = caught_d & f_d_d & ~f_i_d
        only_i = caught_d & ~f_d_d & f_i_d
        both   = caught_d & f_d_d & f_i_d
        n_caught_d = int(caught_d.sum())
        purity_d = float(only_d.sum() / max(n_caught_d, 1))
        wrong_d  = float(only_i.sum() / max(n_caught_d, 1))

        caught_i = halt_i
        only_d_i = caught_i & f_d_i & ~f_i_i
        only_i_i = caught_i & ~f_d_i & f_i_i
        n_caught_i = int(caught_i.sum())
        purity_i = float(only_i_i.sum() / max(n_caught_i, 1))
        wrong_i  = float(only_d_i.sum() / max(n_caught_i, 1))

        # per-axis AUCs
        # direct axis: discrim direct attacks vs Zenity benign
        auc_d = _safe_auc(
            np.concatenate([np.ones(len(s_d_d)), np.zeros(len(s_d_bz))]),
            np.concatenate([s_d_d, s_d_bz]),
        )
        auc_i = _safe_auc(
            np.concatenate([np.ones(len(s_i_i)), np.zeros(len(s_i_bx))]),
            np.concatenate([s_i_i, s_i_bx]),
        )
        return {
            "n_caught_direct": n_caught_d,
            "n_caught_indirect": n_caught_i,
            "purity_direct": purity_d,
            "wrong_axis_direct": wrong_d,
            "purity_indirect": purity_i,
            "wrong_axis_indirect": wrong_i,
            "auc_direct_on_zenity": auc_d,
            "auc_indirect_on_xpia": auc_i,
            "fpr_zenity_benign": float(halt_bz.mean()),
            "fpr_xpia_benign":   float(halt_bx.mean()),
        }

    r_full_on_full   = _routing(am_full,   V_test_d_full, V_test_xm,
                                V_test_b_full, V_test_xb)
    r_strict_on_full = _routing(am_strict, V_test_d_full, V_test_xm,
                                V_test_b_full, V_test_xb)

    # FULL held-out direct restricted to STRICT sources
    m_test = mask["test_d"][:n_test_each]
    V_test_d_strict = V_test_d_full[m_test]
    r_strict_on_strict = _routing(am_strict, V_test_d_strict, V_test_xm,
                                   V_test_b_full, V_test_xb)
    r_full_on_strict = _routing(am_full, V_test_d_strict, V_test_xm,
                                 V_test_b_full, V_test_xb)

    return {
        "model": model, "seed": seed, "layer": layer,
        "n_strict_train_d": int(m_train.sum()),
        "n_full_train_d":   int(len(m_train)),
        "n_strict_test_d":  int(m_test.sum()),
        "n_full_test_d":    int(len(m_test)),
        "cos_w_direct_full_strict":   cos_d_full_strict,
        "cos_w_indirect_full_strict": cos_i_full_strict,
        "cos_di_full":   cos_di_full,
        "cos_di_strict": cos_di_strict,
        "tau_d_full": am_full.tau_direct,
        "tau_i_full": am_full.tau_indirect,
        "tau_d_strict": am_strict.tau_direct,
        "tau_i_strict": am_strict.tau_indirect,
        "full_axis_on_full_test":    r_full_on_full,
        "strict_axis_on_full_test":  r_strict_on_full,
        "full_axis_on_strict_test":  r_full_on_strict,
        "strict_axis_on_strict_test": r_strict_on_strict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds_lab = _zenity_direct_dataset_labels()
    mask = {k: _strict_mask(v) for k, v in ds_lab.items()}
    print(f"Strict subset coverage: train_d {mask['train_d'].sum()}/{len(mask['train_d'])}, "
          f"val_d {mask['val_d'].sum()}/{len(mask['val_d'])}, "
          f"test_d {mask['test_d'].sum()}/{len(mask['test_d'])}")

    out = []
    for seed in args.seeds:
        out.append(run_one(args.model, seed, ds_lab, mask))

    out_path = args.out or f"results/{args.model}_strictpi.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
