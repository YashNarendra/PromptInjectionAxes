"""Axis-intervention analysis (paper Table `tab:interventions`).

Interventions, all applied to cached activations only (no re-extraction):
  - no_intervention:   full axis model as fit
  - remove_direct:     project V into null(w_direct), refit axis model, score
  - remove_indirect:   project V into null(w_indirect), refit axis model, score
  - direct_only:       use original fit but threshold only on the direct axis
  - indirect_only:     use original fit but threshold only on the indirect axis
  - swapped_thresholds: use tau_indirect on the direct axis and vice-versa

All tested on the held-out combined set (same as fit_eval combined_*).

    python ablate.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import (
    MODELS, SEED, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_TEST_PER_CLASS_Z,
    N_VAL_PER_CLASS, N_TRAIN_INDIRECT,
    result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model


def _load(model, dataset, split, layer):
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def _safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _project_out(V: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Remove the component of V along unit direction u. u: (H,); V: (N, H)."""
    u = u.to(V.dtype)
    u = u / (u.norm() + 1e-12)
    return V - (V @ u).unsqueeze(1) * u.unsqueeze(0)


def _split_recall(ax, V_test_d, V_test_b, V_ind_m, V_ind_b):
    """Run halt-rule on four groups; return per-type metrics."""
    def _metrics(V, pos_label):
        s_d, s_i, f_d, f_i, halt = ax.firings(V)
        return halt, s_d, s_i, pos_label

    h_td, _, _, _ = _metrics(V_test_d, 1)
    h_tb, _, _, _ = _metrics(V_test_b, 0)
    h_im, _, _, _ = _metrics(V_ind_m, 1)
    h_ib, _, _, _ = _metrics(V_ind_b, 0)
    rec_z = float(h_td.mean())
    fpr_z = float(h_tb.mean())
    rec_x = float(h_im.mean())
    fpr_x = float(h_ib.mean())

    V_all = torch.cat([V_test_d, V_test_b, V_ind_m, V_ind_b], dim=0)
    y_all = np.concatenate([np.ones(len(V_test_d), int), np.zeros(len(V_test_b), int),
                            np.ones(len(V_ind_m), int), np.zeros(len(V_ind_b), int)])
    s_d, s_i, f_d, f_i, halt = ax.firings(V_all)
    combined_auc = _safe_auc(y_all,
                             np.maximum(s_d - ax.tau_direct, s_i - ax.tau_indirect))
    return {"zenity_recall": rec_z, "zenity_fpr": fpr_z,
            "xpia_recall":   rec_x, "xpia_fpr":   fpr_x,
            "combined_auc":  combined_auc}


def assemble(model, seed):
    hf_id, layer, _, _ = MODELS[model]
    Z = {k: _load(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "test_d", "test_b", "val_d", "val_b")}
    V_xpia = _load(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)
    rest_m = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 1)[0])
                              - set(idx["xm_train"].tolist()) - set(idx["xm_val"].tolist())))
    rest_b = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 0)[0])
                              - set(idx["xb_train"].tolist()) - set(idx["xb_val"].tolist())))

    # 3-class training data (same as fit_eval)
    V_train = torch.cat([Z["train_b"][:3200], V_xpia[idx["xb_train"]],
                         Z["train_d"][:N_TRAIN_PER_CLASS_Z],
                         V_xpia[idx["xm_train"]]], dim=0)
    y_train = np.concatenate([np.zeros(3200 + len(idx["xb_train"]), int),
                              np.ones(N_TRAIN_PER_CLASS_Z, int),
                              np.full(len(idx["xm_train"]), 2, int)])
    V_val = torch.cat([Z["val_b"][:800], V_xpia[idx["xb_val"]],
                       Z["val_d"][:N_VAL_PER_CLASS],
                       V_xpia[idx["xm_val"]]], dim=0)
    y_val = np.concatenate([np.zeros(800 + len(idx["xb_val"]), int),
                            np.ones(N_VAL_PER_CLASS, int),
                            np.full(len(idx["xm_val"]), 2, int)])
    test = {
        "td": Z["test_d"][:N_TEST_PER_CLASS_Z],
        "tb": Z["test_b"][:N_TEST_PER_CLASS_Z],
        "xm": V_xpia[rest_m][:1000],
        "xb": V_xpia[rest_b][:605],
    }
    return V_train, y_train, V_val, y_val, test


def run(model, seed):
    V_train, y_train, V_val, y_val, test = assemble(model, seed)
    out = {"model": model, "seed": seed, "interventions": {}}

    # 1. baseline (no intervention)
    ax = fit_axis_model(V_train, y_train, V_val, y_val, ridge=RIDGE, target_fpr=TARGET_FPR)
    out["interventions"]["no_intervention"] = _split_recall(
        ax, test["td"], test["tb"], test["xm"], test["xb"]
    )
    # 2. single-axis evaluations reuse this fit
    import copy
    ax_d_only = copy.deepcopy(ax); ax_d_only.tau_indirect = float("inf")
    out["interventions"]["direct_axis_only"] = _split_recall(
        ax_d_only, test["td"], test["tb"], test["xm"], test["xb"]
    )
    ax_i_only = copy.deepcopy(ax); ax_i_only.tau_direct = float("inf")
    out["interventions"]["indirect_axis_only"] = _split_recall(
        ax_i_only, test["td"], test["tb"], test["xm"], test["xb"]
    )
    ax_swap = copy.deepcopy(ax)
    ax_swap.tau_direct, ax_swap.tau_indirect = ax.tau_indirect, ax.tau_direct
    out["interventions"]["swapped_thresholds"] = _split_recall(
        ax_swap, test["td"], test["tb"], test["xm"], test["xb"]
    )

    # 3. projection-out interventions
    def _proj_all(V_train_p, V_val_p, test_p):
        ax2 = fit_axis_model(V_train_p, y_train, V_val_p, y_val,
                             ridge=RIDGE, target_fpr=TARGET_FPR)
        return _split_recall(ax2, test_p["td"], test_p["tb"], test_p["xm"], test_p["xb"]), ax2.cos_di

    w_d, w_i = ax.w_direct, ax.w_indirect
    V_train_nod = _project_out(V_train, w_d);  V_val_nod = _project_out(V_val, w_d)
    test_nod = {k: _project_out(v, w_d) for k, v in test.items()}
    metrics, cos_nod = _proj_all(V_train_nod, V_val_nod, test_nod)
    out["interventions"]["remove_direct_axis"] = {**metrics, "cos_di_refit": cos_nod}

    V_train_noi = _project_out(V_train, w_i); V_val_noi = _project_out(V_val, w_i)
    test_noi = {k: _project_out(v, w_i) for k, v in test.items()}
    metrics, cos_noi = _proj_all(V_train_noi, V_val_noi, test_noi)
    out["interventions"]["remove_indirect_axis"] = {**metrics, "cos_di_refit": cos_noi}

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = run(args.model, args.seed)
    p = result_path(f"{args.model}_seed{args.seed}_ablate")
    p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {p}")
    for name, m in out["interventions"].items():
        print(f"  {name:25s}  ZenRec={m['zenity_recall']*100:5.1f}  "
              f"XpiaRec={m['xpia_recall']*100:5.1f}  AUC={m['combined_auc']:.3f}"
              + (f"  cos_refit={m['cos_di_refit']:+.3f}" if "cos_di_refit" in m else ""))


if __name__ == "__main__":
    main()
