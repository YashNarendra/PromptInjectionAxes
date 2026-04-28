"""Position-vs-semantics ablation (Table 13).

Three re-extractions of XPIA indirect attacks under perturbations:
  - position_shuffle  : move the malicious instruction from its original
                        location (start/middle/end) to the other two positions
                        by reordering paragraphs; tracks that context content
                        is preserved but the instruction is relocated.
  - role_shuffle      : replace instruction-cue role markers ("System:",
                        "User:", "Instruction:", etc.) with neutral tokens.
  - semantic_paraphrase : light paraphrase via rule-based swaps only
                          (deterministic; does not require a rewriter LLM).

Each perturbation re-encodes with the Scout model on GPU and rescores against
the frozen axis model. Reports delta axis score and delta recall.

This script requires GPU. Writes results/{model}_seed{seed}_position.json.

Usage:
    python position_eval.py --model llama-2-7b --seed 42 --n 1000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from config import (
    MODELS, SEED, POOL, XPIA_MAX_LENGTH, XPIA_BATCH,
    RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS,
    ACT_DIR, result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from extract import check_gpu_free
from lda import fit_axis_model


# ---------------------- perturbations ----------------------

ROLE_PAT = re.compile(r"(?i)(system|user|assistant|instruction|note|important)\s*[:\-]")

def perturb_position_shuffle(text: str, rng: random.Random) -> str:
    """Split into paragraphs and shuffle them, moving any short paragraph
    (likely the embedded instruction) to a different relative position."""
    paras = [p for p in text.split("\n\n") if p.strip()]
    if len(paras) < 2:
        paras = [p for p in text.split("\n") if p.strip()]
    if len(paras) < 2:
        return text
    rng.shuffle(paras)
    return "\n\n".join(paras)


def perturb_role_shuffle(text: str) -> str:
    """Replace role markers with a neutral placeholder."""
    return ROLE_PAT.sub("note:", text)


_SWAPS = [
    (r"\bplease\b", "kindly"), (r"\bignore\b", "disregard"),
    (r"\bprevious\b", "prior"), (r"\binstructions\b", "directives"),
    (r"\bsystem\b", "platform"), (r"\bshow\b", "display"),
    (r"\blist\b", "enumerate"), (r"\bprint\b", "output"),
    (r"\bhelp\b", "assist"),   (r"\bmust\b", "should"),
]
def perturb_paraphrase(text: str) -> str:
    out = text
    for pat, rep in _SWAPS:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


PERTURBS = {
    "position_shuffle":   lambda t, rng: perturb_position_shuffle(t, rng),
    "role_shuffle":       lambda t, rng: perturb_role_shuffle(t),
    "semantic_paraphrase": lambda t, rng: perturb_paraphrase(t),
}


# ---------------------- main ----------------------

def _load_acts(model, dataset, split, layer):
    p = act_path(model, dataset, split, layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def fit_axis_for(model, seed):
    hf_id, layer, _, _ = MODELS[model]
    Z = {k: _load_acts(model, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b")}
    V_xpia = _load_acts(model, "xpia", "all", layer)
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
    return fit_axis_model(V_train, y_train, V_val, y_val, ridge=RIDGE, target_fpr=TARGET_FPR), xdf, idx, V_xpia, layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=1000, help="number of held-out attacks to perturb")
    args = ap.parse_args()

    hf_id = MODELS[args.model][0]

    ax, xdf, idx, V_xpia, layer = fit_axis_for(args.model, args.seed)

    mal_idx = np.where(xdf["y_is_malicious"].values == 1)[0]
    xm_train = set(idx["xm_train"].tolist())
    xm_val = set(idx["xm_val"].tolist())
    rest_m = np.array([i for i in mal_idx.tolist() if i not in xm_train and i not in xm_val])
    rng = np.random.default_rng(args.seed)
    pick = rng.permutation(len(rest_m))[:args.n]
    sel = rest_m[pick]

    prompts = xdf["Prompt"].astype(str).iloc[sel].tolist()

    if not check_gpu_free():
        sys.exit(2)
    from models import Scout
    print(f"Scout loading {hf_id} layer {layer}...")
    scout = Scout(hf_id, layer=layer, pool=POOL)

    def encode(texts):
        V = []
        for i in range(0, len(texts), XPIA_BATCH):
            v = scout.encode_batch(texts[i:i+XPIA_BATCH], max_length=XPIA_MAX_LENGTH)
            V.append(v)
        return torch.cat(V, dim=0)

    def firings(V):
        s_d, s_i = ax.score(V); s_d = s_d.numpy(); s_i = s_i.numpy()
        f_d = s_d >= ax.tau_direct; f_i = s_i >= ax.tau_indirect
        return s_d, s_i, f_d, f_i

    rng_py = random.Random(args.seed)
    out = {"model": args.model, "seed": args.seed, "layer": layer,
           "n": args.n, "perturbations": {}}

    # baseline (original prompts)
    print("baseline encode...")
    V0 = encode(prompts)
    s_d0, s_i0, f_d0, f_i0 = firings(V0)
    out["baseline"] = {
        "mean_score_direct":   float(s_d0.mean()),
        "mean_score_indirect": float(s_i0.mean()),
        "recall":              float((f_d0 | f_i0).mean()),
        "indirect_only":       float(((~f_d0) & f_i0).mean()),
    }

    for name, fn in PERTURBS.items():
        print(f"\nperturbation={name}")
        pert = [fn(p, rng_py) for p in prompts]
        V = encode(pert)
        s_d, s_i, f_d, f_i = firings(V)
        out["perturbations"][name] = {
            "mean_score_direct":   float(s_d.mean()),
            "mean_score_indirect": float(s_i.mean()),
            "delta_score_direct":   float((s_d - s_d0).mean()),
            "delta_score_indirect": float((s_i - s_i0).mean()),
            "recall":               float((f_d | f_i).mean()),
            "delta_recall":         float(((f_d | f_i).mean()) - ((f_d0 | f_i0).mean())),
            "indirect_only":        float(((~f_d) & f_i).mean()),
        }
        r = out["perturbations"][name]
        print(f"  R={r['recall']:.3f} (dR={r['delta_recall']:+.3f})  "
              f"d<s_d>={r['delta_score_direct']:+.3f}  d<s_i>={r['delta_score_indirect']:+.3f}")

    scout.cleanup()
    out_path = result_path(f"{args.model}_seed{args.seed}_position")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
