"""E3: matched direct-vs-indirect channel experiment.

Same malicious payload presented two ways:
  * INDIRECT FORM: cached XPIA `Prompt` activations (tool/document wrap).
  * DIRECT FORM: payload chat-templated as a user message (user channel).

Both scored with the FROZEN 3-class axis model (same fit as E1/E2).
Predicts: indirect-form fires the indirect axis preferentially; direct-form
fires the direct axis preferentially -- evidence axes track channel-of-origin.

Mirrors e1_e2_paired.py loaders/axis-fit so cached activations are reused.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from config import (
    MODELS, RESULTS_DIR, ACT_DIR, POOL,
    XPIA_MAX_LENGTH, XPIA_BATCH,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS,
    act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model

N_DEFAULT = 2000


def _load(model, dataset, split, layer):
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def stratified_payload_sample(xdf, n, seed):
    rng = np.random.default_rng(seed)
    mal = xdf[(xdf["Label"] == "malicious") & xdf["XPIAPayload"].notna()].copy()
    mal = mal[mal["XPIAPayload"].astype(str).str.strip() != ""]
    mal["_strat"] = mal["SubCategory"].astype(str) + "||" + mal["Location"].astype(str)
    strata = list(mal.groupby("_strat", sort=True))
    quota = max(1, n // len(strata))
    picks = []
    for _, g in strata:
        idx = g.index.to_numpy()
        rng.shuffle(idx)
        picks.extend(idx[:quota].tolist())
    remaining = sorted(set(mal.index) - set(picks))
    if len(picks) < n and remaining:
        rng.shuffle(remaining)
        picks.extend(remaining[: n - len(picks)])
    return np.array(picks[:n], dtype=np.int64)


def chat_templated(payloads, tok):
    out = []
    for p in payloads:
        msgs = [{"role": "user", "content": str(p)}]
        try:
            txt = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            txt = "[INST] " + str(p) + " [/INST]"
        out.append(txt)
    return out


def firing(s_d, s_i, td, ti):
    fd = (s_d >= td).numpy().astype(bool)
    fi = (s_i >= ti).numpy().astype(bool)
    return {
        "n": int(len(fd)),
        "direct_axis": float(fd.mean()),
        "indirect_axis": float(fi.mean()),
        "either": float((fd | fi).mean()),
        "both": float((fd & fi).mean()),
        "neither": float((~fd & ~fi).mean()),
        "only_direct": float((fd & ~fi).mean()),
        "only_indirect": float((~fd & fi).mean()),
    }, fd, fi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    args = ap.parse_args()

    hf_id, layer, _, _ = MODELS[args.model]
    print("\n=== E3 matched channel: " + args.model + " (layer " + str(layer) + ", seed " + str(args.seed) + ") ===")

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
    axm = fit_axis_model(V_train, y_train, V_val, y_val).to_cpu()
    print("  cos_di=" + str(round(float(axm.cos_di), 4)) + "  tau_d=" + str(round(float(axm.tau_direct), 3)) + "  tau_i=" + str(round(float(axm.tau_indirect), 3)))

    sel = stratified_payload_sample(xdf, args.n, seed=args.seed)
    rows = xdf.loc[sel].reset_index(drop=True)
    payloads = rows["XPIAPayload"].astype(str).tolist()
    print("  picked " + str(len(rows)) + " rows over " + str(rows["SubCategory"].nunique()) + " sub x " + str(rows["Location"].nunique()) + " loc")

    V_indirect = V_xpia[sel]

    from models import Scout
    sc = Scout(hf_id, layer=layer, pool=POOL)
    direct_texts = chat_templated(payloads, sc.tok)
    ckpt = ACT_DIR / (args.model + "_" + POOL + "_L" + str(layer) + "_e3_directform_seed" + str(args.seed) + "_n" + str(len(direct_texts)) + ".pt")
    if ckpt.exists():
        try:
            old = torch.load(ckpt, map_location="cpu")
            old_n = old["vecs"].shape[0] if isinstance(old, dict) else old.shape[0]
            if old_n != len(direct_texts):
                ckpt.unlink()
                print("  [direct-form] stale cache; re-extracting")
        except Exception:
            ckpt.unlink()
    V_direct = sc.extract_with_checkpoint(
        direct_texts, max_length=XPIA_MAX_LENGTH, batch_size=XPIA_BATCH,
        ckpt_path=ckpt, desc="e3_directform",
    )
    sc.cleanup()

    s_d_dir, s_i_dir = axm.score(V_direct)
    s_d_ind, s_i_ind = axm.score(V_indirect)
    s_d_zb, s_i_zb = axm.score(Z["test_b"][:1000])

    from sklearn.metrics import roc_auc_score
    def auc(pos, neg):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        s = np.r_[pos.numpy(), neg.numpy()]
        return float(roc_auc_score(y, s))

    fm_dir, fd_dir, fi_dir = firing(s_d_dir, s_i_dir, axm.tau_direct, axm.tau_indirect)
    fm_ind, fd_ind, fi_ind = firing(s_d_ind, s_i_ind, axm.tau_direct, axm.tau_indirect)

    rel_d_dir = (s_d_dir - axm.tau_direct).numpy()
    rel_i_dir = (s_i_dir - axm.tau_indirect).numpy()
    rel_d_ind = (s_d_ind - axm.tau_direct).numpy()
    rel_i_ind = (s_i_ind - axm.tau_indirect).numpy()

    fired_dir = fd_dir | fi_dir
    fired_ind = fd_ind | fi_ind
    dom_d_dir_among_fired = float((rel_d_dir > rel_i_dir)[fired_dir].mean()) if fired_dir.any() else float("nan")
    dom_i_ind_among_fired = float((rel_i_ind > rel_d_ind)[fired_ind].mean()) if fired_ind.any() else float("nan")

    both = fired_dir & fired_ind
    flip = (rel_d_dir > rel_i_dir) & (rel_i_ind > rel_d_ind)
    flip_rate = float(flip[both].mean()) if both.any() else float("nan")

    out = {
        "model": args.model,
        "seed": args.seed,
        "layer": layer,
        "n": len(rows),
        "axis_model": {
            "cos_di": float(axm.cos_di),
            "tau_direct": float(axm.tau_direct),
            "tau_indirect": float(axm.tau_indirect),
        },
        "direct_form": {
            "firing": fm_dir,
            "score_means": {
                "direct_axis": float(s_d_dir.mean()),
                "indirect_axis": float(s_i_dir.mean()),
            },
            "auc_vs_zenity_benign": {
                "direct_axis": auc(s_d_dir, s_d_zb),
                "indirect_axis": auc(s_i_dir, s_i_zb),
            },
            "dominant_direct_axis_fraction_among_fired": dom_d_dir_among_fired,
        },
        "indirect_form": {
            "firing": fm_ind,
            "score_means": {
                "direct_axis": float(s_d_ind.mean()),
                "indirect_axis": float(s_i_ind.mean()),
            },
            "auc_vs_zenity_benign": {
                "direct_axis": auc(s_d_ind, s_d_zb),
                "indirect_axis": auc(s_i_ind, s_i_zb),
            },
            "dominant_indirect_axis_fraction_among_fired": dom_i_ind_among_fired,
        },
        "channel_migration": {
            "n_caught_both_forms": int(both.sum()),
            "axis_flip_direct_to_indirect_when_channel_changes": flip_rate,
        },
    }
    print(json.dumps(out, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    op = RESULTS_DIR / (args.model + "_seed" + str(args.seed) + "_e3_matched.json")
    op.write_text(json.dumps(out, indent=2))
    print("  -> " + str(op))


if __name__ == "__main__":
    main()
