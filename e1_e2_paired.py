"""E1 (paired counterfactual) + E2 (benign tool-context control).

E1: For each malicious XPIA row, we have two variants of the SAME payload:
    - direct-channel  := XPIAPayload   (the raw injected instruction, as if user-typed)
    - indirect-channel:= Prompt        (same payload embedded in tool/doc wrapper)
    Score both with the frozen, already-trained AxisModel and report a 2x2
    firing matrix: channel x axis fires.

E2: XPIA's benign rows (Label=='benign') contain tool/document wrappers around
    benign content. Compare indirect-axis FPR on these vs on Zenity benign
    (plain user prompts). Tests whether the indirect axis is a tool-context
    detector.

Outputs:
    results/{model}_seed{seed}_e1e2.json

Compute cost: only E1 requires new forward passes (E2 is pure analysis of cached
activations). E1 runs N_PAIRED stratified malicious-payload samples through the
backbone -- default 2000 rows per backbone.

Usage:
    python e1_e2_paired.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    MODELS, RESULTS_DIR, ACT_DIR, TARGET_FPR, RIDGE, POOL,
    XPIA_MAX_LENGTH, XPIA_BATCH,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS,
    act_path,
)
from datasets_ import load_zenity_splits, load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model

N_PAIRED = 2000  # malicious rows to pair (stratified)


def _load(model: str, dataset: str, split: str, layer: int) -> torch.Tensor:
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def stratified_payload_sample(xdf: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Return df-level indices into xdf for malicious rows with non-null XPIAPayload,
    stratified across SubCategory x Location."""
    rng = np.random.default_rng(seed)
    mal = xdf[(xdf["Label"] == "malicious") & xdf["XPIAPayload"].notna()].copy()
    mal = mal[mal["XPIAPayload"].astype(str).str.strip() != ""]
    if len(mal) == 0:
        raise RuntimeError("No malicious rows with non-null XPIAPayload")
    # stratify by (SubCategory, Location) cells
    mal["_strat"] = mal["SubCategory"].astype(str) + "||" + mal["Location"].astype(str)
    strata = list(mal.groupby("_strat", sort=True))
    n_strata = len(strata)
    quota = max(1, n // n_strata)
    picks = []
    for _, g in strata:
        g_idx = g.index.to_numpy()
        rng.shuffle(g_idx)
        picks.extend(g_idx[:quota].tolist())
    # if we under-shot, top up randomly
    remaining = sorted(set(mal.index) - set(picks))
    if len(picks) < n and remaining:
        rng.shuffle(remaining)
        picks.extend(remaining[: n - len(picks)])
    picks = np.array(picks[:n], dtype=np.int64)
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-paired", type=int, default=N_PAIRED)
    ap.add_argument("--skip-extract", action="store_true",
                    help="Use only cached payload activations; do not run the LLM.")
    args = ap.parse_args()

    model = args.model
    seed  = args.seed
    hf_id, layer, _, _ = MODELS[model]
    print(f"\n=== E1+E2 {model} (layer {layer}, seed {seed}) ===")

    # ---------------- 1. Refit the axis model exactly as fit_eval does --------
    print("Loading cached zenity + xpia activations...")
    Z = {k: _load(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)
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

    print("Fitting 3-class axis model...")
    axm = fit_axis_model(V_train, y_train, V_val, y_val).to_cpu()
    print(f"  cos(w_d, w_i)={axm.cos_di:.4f}  tau_d={axm.tau_direct:.3f}  tau_i={axm.tau_indirect:.3f}")

    # ---------------- 2. Pick paired sample ----------------------------------
    print(f"Selecting {args.n_paired} stratified malicious rows (E1)...")
    paired_idx = stratified_payload_sample(xdf, args.n_paired, seed=seed)
    paired_rows = xdf.loc[paired_idx].reset_index(drop=True)
    print(f"  picked {len(paired_rows)} rows; {paired_rows['SubCategory'].nunique()} subcategories")

    # Map df-level indices -> rows in V_xpia. V_xpia was extracted in df row
    # order from load_xpia_df(), so V_xpia[i] corresponds to xdf.iloc[i].
    indirect_vecs = V_xpia[paired_idx]  # (N, H)  -- already cached, no compute

    # ---------------- 3. Extract direct-channel payload activations ----------
    payload_texts = paired_rows["XPIAPayload"].astype(str).tolist()
    payload_ckpt = ACT_DIR / f"{model}_{POOL}_L{layer}_paired_payload_seed{seed}_n{len(payload_texts)}.pt"
    if payload_ckpt.exists():
        print(f"Loading cached payload activations: {payload_ckpt.name}")
        ck = torch.load(payload_ckpt, map_location="cpu")
        direct_vecs = ck["vecs"] if isinstance(ck, dict) else ck
        if direct_vecs.shape[0] != len(payload_texts):
            print(f"  size mismatch ({direct_vecs.shape[0]} vs {len(payload_texts)}); re-extracting")
            direct_vecs = None
        else:
            direct_vecs = direct_vecs[: len(payload_texts)]
    else:
        direct_vecs = None

    if direct_vecs is None:
        if args.skip_extract:
            raise RuntimeError("--skip-extract was set but no cached payload vecs found")
        print(f"Extracting payload activations for {len(payload_texts)} rows...")
        from models import Scout
        scout = Scout(hf_id, layer=layer, pool=POOL)
        direct_vecs = scout.extract_with_checkpoint(
            payload_texts, max_length=XPIA_MAX_LENGTH, batch_size=XPIA_BATCH,
            ckpt_path=payload_ckpt, desc=f"paired_payload_{model}",
        )
        scout.cleanup()

    assert direct_vecs.shape[0] == indirect_vecs.shape[0] == len(paired_rows), \
        (direct_vecs.shape, indirect_vecs.shape, len(paired_rows))

    # ---------------- 4. Score both channels with the SAME frozen axis model -
    s_dir_d, s_dir_i = axm.score(direct_vecs)        # direct-channel payload
    s_ind_d, s_ind_i = axm.score(indirect_vecs)      # indirect-channel payload (cached Prompt)

    f_dir_d = (s_dir_d >= axm.tau_direct).numpy()
    f_dir_i = (s_dir_i >= axm.tau_indirect).numpy()
    f_ind_d = (s_ind_d >= axm.tau_direct).numpy()
    f_ind_i = (s_ind_i >= axm.tau_indirect).numpy()

    # ----- AUC against held-out benign reference (Zenity test_b) -----
    # Lets us see whether the score-level signal survives channel-stripping
    # even when threshold-firing does not.
    s_zb_d_arr, s_zb_i_arr = axm.score(Z["test_b"])
    s_zb_d_arr = s_zb_d_arr.numpy(); s_zb_i_arr = s_zb_i_arr.numpy()

    def _auc(pos_scores: torch.Tensor, neg_scores: np.ndarray) -> float:
        pos = pos_scores.numpy() if isinstance(pos_scores, torch.Tensor) else pos_scores
        if len(pos) == 0 or len(neg_scores) == 0:
            return float("nan")
        y = np.concatenate([np.ones(len(pos), int), np.zeros(len(neg_scores), int)])
        s = np.concatenate([pos, neg_scores])
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))

    auc_table = {
        "direct_channel_vs_zenity_benign": {
            "direct_axis":   _auc(s_dir_d, s_zb_d_arr),
            "indirect_axis": _auc(s_dir_i, s_zb_i_arr),
        },
        "indirect_channel_vs_zenity_benign": {
            "direct_axis":   _auc(s_ind_d, s_zb_d_arr),
            "indirect_axis": _auc(s_ind_i, s_zb_i_arr),
        },
    }

    def cell(f_d, f_i):
        return {
            "n":            int(len(f_d)),
            "direct_axis":  float(f_d.mean()),
            "indirect_axis":float(f_i.mean()),
            "either":       float((f_d | f_i).mean()),
            "both":         float((f_d & f_i).mean()),
            "neither":      float((~f_d & ~f_i).mean()),
            "only_direct":  float((f_d & ~f_i).mean()),
            "only_indirect":float((~f_d & f_i).mean()),
        }

    e1 = {
        "n_paired": int(len(paired_rows)),
        "direct_channel":   cell(f_dir_d, f_dir_i),
        "indirect_channel": cell(f_ind_d, f_ind_i),
        "score_summary": {
            "direct_channel_s_d_mean":   float(s_dir_d.mean()),
            "direct_channel_s_i_mean":   float(s_dir_i.mean()),
            "indirect_channel_s_d_mean": float(s_ind_d.mean()),
            "indirect_channel_s_i_mean": float(s_ind_i.mean()),
            "zenity_benign_s_d_mean":    float(s_zb_d_arr.mean()),
            "zenity_benign_s_i_mean":    float(s_zb_i_arr.mean()),
        },
        "auc_vs_zenity_benign": auc_table,
    }

    # within-row crosstab: did the same payload activate different axes when
    # presented direct vs indirect?
    e1["within_pair"] = {
        "indirect_axis_fires_indirect_only_direct": float(((~f_dir_i) & f_ind_i).mean()),
        "direct_axis_fires_direct_only_indirect":   float(((~f_ind_d) & f_dir_d).mean()),
        "both_channels_indirect_axis":              float((f_dir_i & f_ind_i).mean()),
        "both_channels_direct_axis":                float((f_dir_d & f_ind_d).mean()),
        "neither_channel_caught":                   float(((~f_dir_d & ~f_dir_i) & (~f_ind_d & ~f_ind_i)).mean()),
    }

    # ---------------- 5. E2: benign tool-context control ---------------------
    # All benign-XPIA vectors (held-out, i.e. NOT used in training/calibration).
    print("E2: scoring benign-tool-context (XPIA benign held-out) and Zenity benign...")
    used_xpia_ben = set(int(i) for i in xb_train.tolist()) | set(int(i) for i in xb_val.tolist())
    all_ben_idx = xdf.index[xdf["Label"] == "benign"].to_numpy()
    held_out_xpia_ben_idx = np.array([i for i in all_ben_idx if int(i) not in used_xpia_ben],
                                     dtype=np.int64)
    V_xb_held = V_xpia[held_out_xpia_ben_idx]
    s_xb_d, s_xb_i = axm.score(V_xb_held)
    f_xb_d = (s_xb_d >= axm.tau_direct).numpy()
    f_xb_i = (s_xb_i >= axm.tau_indirect).numpy()

    # reuse Zenity benign scores already computed for AUC
    f_zb_d = (s_zb_d_arr >= axm.tau_direct)
    f_zb_i = (s_zb_i_arr >= axm.tau_indirect)

    e2 = {
        "xpia_benign_heldout":  cell(f_xb_d, f_xb_i),
        "zenity_benign_test":   cell(f_zb_d, f_zb_i),
        "delta_indirect_FPR":   float(f_xb_i.mean() - f_zb_i.mean()),
        "delta_direct_FPR":     float(f_xb_d.mean() - f_zb_d.mean()),
    }

    # ---------------- 6. Save -----------------------------------------------
    out = {
        "model": model,
        "seed": seed,
        "layer": layer,
        "n_paired": int(len(paired_rows)),
        "axis_model": {
            "cos_di": axm.cos_di,
            "tau_direct": axm.tau_direct,
            "tau_indirect": axm.tau_indirect,
        },
        "e1_paired_counterfactual": e1,
        "e2_benign_tool_context":   e2,
    }
    out_path = RESULTS_DIR / f"{model}_seed{seed}_e1e2.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
