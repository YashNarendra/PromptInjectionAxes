"""2D score-space figure: (s_direct, s_indirect) scatter with threshold lines.

Reads activations, refits axis model, plots 4 classes, saves to figs/.

    python plot.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    hf_id, layer, _, _ = MODELS[args.model]
    Z = {k: _load(args.model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}
    V_xpia = _load(args.model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=args.seed)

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
    ax = fit_axis_model(V_train, y_train, V_val, y_val, ridge=RIDGE, target_fpr=TARGET_FPR)

    rest_m = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 1)[0])
                             - set(idx["xm_train"].tolist()) - set(idx["xm_val"].tolist())))
    rest_b = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 0)[0])
                             - set(idx["xb_train"].tolist()) - set(idx["xb_val"].tolist())))

    groups = [
        ("DirectMix benign",   Z["test_b"][:N_TEST_PER_CLASS_Z], "tab:green",   ".", 0.4),
        ("IndirectCorpus benign",     V_xpia[rest_b][:605],             "tab:olive",   ".", 0.4),
        ("Direct attacks",  Z["test_d"][:N_TEST_PER_CLASS_Z], "tab:red",     "x", 0.5),
        ("Indirect attacks", V_xpia[rest_m][:1000],           "tab:blue",    "+", 0.5),
    ]
    fig, ax_plot = plt.subplots(figsize=(6.5, 5.2))
    for name, V, color, marker, alpha in groups:
        s_d, s_i = ax.score(V)
        ax_plot.scatter(s_d.numpy(), s_i.numpy(), s=8, c=color, alpha=alpha,
                        marker=marker, label=f"{name} (n={V.shape[0]})",
                        edgecolors="none")
    ax_plot.axvline(ax.tau_direct,   color="tab:red",  ls="--", lw=1, alpha=0.7)
    ax_plot.axhline(ax.tau_indirect, color="tab:blue", ls="--", lw=1, alpha=0.7)
    ax_plot.set_xlabel(r"$s_{\mathrm{direct}}(v) = (v-\mu_b)^\top w_{\mathrm{direct}}$")
    ax_plot.set_ylabel(r"$s_{\mathrm{indirect}}(v) = (v-\mu_b)^\top w_{\mathrm{indirect}}$")
    ax_plot.set_title(f"{args.model}   cos(w_d,w_i) = {ax.cos_di:+.3f}")
    ax_plot.legend(fontsize=8, loc="best")
    ax_plot.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGS_DIR / f"score_space_{args.model}_seed{args.seed}.pdf"
    fig.savefig(out)
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
