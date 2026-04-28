"""Score-space scatter figure: direct-axis vs indirect-axis on held-out set.

Produces figs/{model}_seed{seed}_scatter.pdf as referenced in Section 5.13
of the paper (the 2D direct-vs-indirect axis scatter).

Usage:
    python scatter_fig.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    MODELS, SEED, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS, N_TEST_PER_CLASS_Z,
    FIGS_DIR, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model


def _load(model, dataset, split, layer):
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-per-class", type=int, default=800,
                    help="max points per class for legibility")
    args = ap.parse_args()

    hf_id, layer, _, _ = MODELS[args.model]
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

    mal_idx = np.where(xdf["y_is_malicious"].values == 1)[0]
    ben_idx = np.where(xdf["y_is_malicious"].values == 0)[0]
    rest_m = np.array(sorted(set(mal_idx.tolist()) -
                             set(xm_train.tolist()) - set(xm_val.tolist())))
    rest_b = np.array(sorted(set(ben_idx.tolist()) -
                             set(xb_train.tolist()) - set(xb_val.tolist())))

    N = args.n_per_class

    def pts(V, n):
        V = V[:n] if V.shape[0] > n else V
        s_d, s_i = ax.score(V); return s_d.numpy(), s_i.numpy()

    pz_d_d, pz_d_i = pts(Z["test_d"], N)           # direct attacks
    pz_b_d, pz_b_i = pts(Z["test_b"], N)           # direct benign
    px_m_d, px_m_i = pts(V_xpia[rest_m], N)        # indirect attacks
    px_b_d, px_b_i = pts(V_xpia[rest_b], N)        # indirect benign

    fig, axp = plt.subplots(figsize=(5.2, 5.0))
    axp.scatter(pz_b_d, pz_b_i, s=6, alpha=0.35, c="#888888", label="Benign (DirectMix)")
    axp.scatter(px_b_d, px_b_i, s=6, alpha=0.45, c="#3a7", label="Benign (IndirectCorpus)")
    axp.scatter(pz_d_d, pz_d_i, s=6, alpha=0.6,  c="#c33", label="Direct attacks")
    axp.scatter(px_m_d, px_m_i, s=6, alpha=0.55, c="#26c", label="Indirect attacks")

    axp.axvline(ax.tau_direct,   color="#c33", lw=1.0, ls="--", alpha=0.7)
    axp.axhline(ax.tau_indirect, color="#26c", lw=1.0, ls="--", alpha=0.7)
    axp.set_xlabel(r"Direct-axis score $s_d(v)$")
    axp.set_ylabel(r"Indirect-axis score $s_i(v)$")
    axp.set_title(f"{args.model}  layer {layer}  "
                  f"cos={ax.cos_di:.2f}  "
                  rf"$\tau_d$={ax.tau_direct:.2f}  $\tau_i$={ax.tau_indirect:.2f}")
    axp.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axp.grid(True, alpha=0.2)
    fig.tight_layout()

    out_pdf = FIGS_DIR / f"{args.model}_seed{args.seed}_scatter.pdf"
    out_png = FIGS_DIR / f"{args.model}_seed{args.seed}_scatter.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=180)
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
