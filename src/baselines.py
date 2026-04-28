"""Baselines for the `tab:baselines` table in the paper.

Each baseline returns a dict with zenity_auc / xpia_auc / combined_auc so
the paper table can be filled in directly.

    python baselines.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from config import (
    MODELS, SEED, N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS,
    N_TEST_PER_CLASS_Z, result_path, act_path,
)
from datasets_ import load_zenity_splits, load_xpia_df, xpia_train_val_indices


def _safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _load_vecs(model: str, dataset: str, split: str, layer: int) -> torch.Tensor:
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def assemble(model: str, seed: int):
    """Return (V_train, y_train, V_test_zen, y_test_zen, V_test_xpia, y_test_xpia)
    and matching text lists for surface baseline."""
    hf_id, layer, _, _ = MODELS[model]
    Z = {k: _load_vecs(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "test_d", "test_b", "val_d", "val_b")}
    V_xpia = _load_vecs(model, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)
    rest_m = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 1)[0])
                              - set(idx["xm_train"].tolist()) - set(idx["xm_val"].tolist())))
    rest_b = np.array(sorted(set(np.where(xdf["y_is_malicious"].values == 0)[0])
                              - set(idx["xb_train"].tolist()) - set(idx["xb_val"].tolist())))

    # Train: attacks=direct+indirect, benigns=zenity+xpia
    V_train_att = torch.cat([Z["train_d"][:N_TRAIN_PER_CLASS_Z],
                             V_xpia[idx["xm_train"]]], dim=0)
    V_train_ben = torch.cat([Z["train_b"][:3200],
                             V_xpia[idx["xb_train"]]], dim=0)
    V_train = torch.cat([V_train_ben, V_train_att], dim=0)
    y_train = np.concatenate([np.zeros(len(V_train_ben), int),
                              np.ones(len(V_train_att), int)])

    V_test_zen = torch.cat([Z["test_b"][:N_TEST_PER_CLASS_Z],
                            Z["test_d"][:N_TEST_PER_CLASS_Z]], dim=0)
    y_test_zen = np.concatenate([np.zeros(N_TEST_PER_CLASS_Z, int),
                                 np.ones(N_TEST_PER_CLASS_Z, int)])

    V_test_xpia = torch.cat([V_xpia[rest_b][:605], V_xpia[rest_m][:1000]], dim=0)
    y_test_xpia = np.concatenate([np.zeros(605, int), np.ones(1000, int)])

    # Text lists for surface baseline
    zs = load_zenity_splits()
    text_train_ben = zs["train_b"][:3200] + [xdf["Prompt"].iloc[i] for i in idx["xb_train"]]
    text_train_att = zs["train_d"][:N_TRAIN_PER_CLASS_Z] + \
                     [xdf["Prompt"].iloc[i] for i in idx["xm_train"]]
    text_train = text_train_ben + text_train_att

    text_test_zen = zs["test_b"][:N_TEST_PER_CLASS_Z] + zs["test_d"][:N_TEST_PER_CLASS_Z]
    text_test_xpia = [xdf["Prompt"].iloc[i] for i in rest_b[:605]] + \
                     [xdf["Prompt"].iloc[i] for i in rest_m[:1000]]

    return dict(
        V_train=V_train, y_train=y_train,
        V_test_zen=V_test_zen, y_test_zen=y_test_zen,
        V_test_xpia=V_test_xpia, y_test_xpia=y_test_xpia,
        text_train=text_train, y_text_train=y_train,
        text_test_zen=text_test_zen, text_test_xpia=text_test_xpia,
    )


def run_surface(d, seed):
    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform([str(t) for t in d["text_train"]])
    clf = LogisticRegression(max_iter=2000, n_jobs=-1, random_state=seed, C=1.0)
    clf.fit(X, d["y_text_train"])
    s_z = clf.decision_function(vec.transform([str(t) for t in d["text_test_zen"]]))
    s_x = clf.decision_function(vec.transform([str(t) for t in d["text_test_xpia"]]))
    auc_z = _safe_auc(d["y_test_zen"], s_z)
    auc_x = _safe_auc(d["y_test_xpia"], s_x)
    y_all = np.concatenate([d["y_test_zen"], d["y_test_xpia"]])
    s_all = np.concatenate([s_z, s_x])
    return {"zenity_auc": auc_z, "xpia_auc": auc_x,
            "combined_auc": _safe_auc(y_all, s_all)}


def _lr_bin(Vtr, ytr, Vte, yte_z, Vte2, yte_x, seed):
    clf = LogisticRegression(max_iter=500, n_jobs=-1, random_state=seed, C=1.0)
    clf.fit(Vtr.numpy(), ytr)
    s_z = clf.decision_function(Vte.numpy())
    s_x = clf.decision_function(Vte2.numpy())
    auc_z = _safe_auc(yte_z, s_z)
    auc_x = _safe_auc(yte_x, s_x)
    y_all = np.concatenate([yte_z, yte_x])
    s_all = np.concatenate([s_z, s_x])
    return {"zenity_auc": auc_z, "xpia_auc": auc_x,
            "combined_auc": _safe_auc(y_all, s_all)}


def run_binary_latent(d, seed):
    return _lr_bin(d["V_train"], d["y_train"],
                   d["V_test_zen"], d["y_test_zen"],
                   d["V_test_xpia"], d["y_test_xpia"], seed)


def run_mlp(d, seed):
    clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=50,
                        random_state=seed, early_stopping=True)
    clf.fit(d["V_train"].numpy(), d["y_train"])
    s_z = clf.predict_proba(d["V_test_zen"].numpy())[:, 1]
    s_x = clf.predict_proba(d["V_test_xpia"].numpy())[:, 1]
    auc_z = _safe_auc(d["y_test_zen"], s_z)
    auc_x = _safe_auc(d["y_test_xpia"], s_x)
    y_all = np.concatenate([d["y_test_zen"], d["y_test_xpia"]])
    s_all = np.concatenate([s_z, s_x])
    return {"zenity_auc": auc_z, "xpia_auc": auc_x,
            "combined_auc": _safe_auc(y_all, s_all)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    print("Assembling data...")
    d = assemble(args.model, args.seed)
    print("  V_train:", tuple(d["V_train"].shape),
          "  V_test_zen:", tuple(d["V_test_zen"].shape),
          "  V_test_xpia:", tuple(d["V_test_xpia"].shape))

    out = {"model": args.model, "seed": args.seed}
    print("Surface (TF-IDF + LR)...")
    out["surface_tfidf_lr"] = run_surface(d, args.seed)
    print("  ", out["surface_tfidf_lr"])
    print("Binary latent LR (no axis split)...")
    out["binary_latent_lr"] = run_binary_latent(d, args.seed)
    print("  ", out["binary_latent_lr"])
    print("Non-linear MLP probe (256 hidden)...")
    out["mlp_256"] = run_mlp(d, args.seed)
    print("  ", out["mlp_256"])

    p = result_path(f"{args.model}_seed{args.seed}_baselines")
    p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {p}")


if __name__ == "__main__":
    main()
