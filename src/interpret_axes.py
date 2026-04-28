"""G8: Axis interpretability via logit-lens projection.

For each (model, seed) we refit the 3-class axis model, extract w_direct
and w_indirect, then project each axis through the model's LM head
(unembedding) to rank vocabulary tokens. The top-K tokens per axis give a
qualitative "what does this axis encode?" picture for the paper.

Memory-friendly: loads the HF model on CPU in fp32, uses only the
lm_head weight matrix, never runs a forward pass.

Output:
  results/{model}_seed{seed}_interpret.json with:
    - cos_di
    - top tokens (k=30) positive + negative, for w_direct and w_indirect
    - logit lens norms / overlap between axes

Usage:
    python interpret_axes.py --model llama-2-7b --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from config import (
    MODELS, SEED, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_TRAIN_INDIRECT, N_VAL_PER_CLASS,
    result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model


def _load(model: str, dataset: str, split: str, layer: int) -> torch.Tensor:
    obj = torch.load(act_path(model, dataset, split, layer=layer),
                     map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def build_axis_model(model_label: str, seed: int):
    """Reproduces the same training assembly as fit_eval.py (class 0/1/2)."""
    hf_id, layer, _, _ = MODELS[model_label]
    Z = {k: _load(model_label, "zenity", k, layer) for k in
         ("train_d", "train_b", "val_d", "val_b")}
    V_xpia = _load(model_label, "xpia", "all", layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=seed)

    # Class 0 = benign (zenity train_b + xpia xb_train), 1 = direct, 2 = indirect
    xb_train = idx["xb_train"]; xm_train = idx["xm_train"]
    xb_val   = idx["xb_val"];   xm_val   = idx["xm_val"]

    V_train = torch.cat([
        Z["train_b"][:N_TRAIN_PER_CLASS_Z],
        V_xpia[xb_train],                           # still benign (from xpia)
        Z["train_d"][:N_TRAIN_PER_CLASS_Z],
        V_xpia[xm_train[:N_TRAIN_INDIRECT]],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(N_TRAIN_PER_CLASS_Z,  dtype=int),
        np.zeros(len(xb_train),        dtype=int),
        np.ones(N_TRAIN_PER_CLASS_Z,   dtype=int),
        2 * np.ones(min(N_TRAIN_INDIRECT, len(xm_train)), dtype=int),
    ])

    V_val = torch.cat([
        Z["val_b"][:N_VAL_PER_CLASS],
        V_xpia[xb_val],
        Z["val_d"][:N_VAL_PER_CLASS],
        V_xpia[xm_val],
    ], dim=0)
    y_val = np.concatenate([
        np.zeros(N_VAL_PER_CLASS,     dtype=int),
        np.zeros(len(xb_val),         dtype=int),
        np.ones(N_VAL_PER_CLASS,      dtype=int),
        2 * np.ones(len(xm_val),      dtype=int),
    ])

    axis = fit_axis_model(V_train, y_train, V_val, y_val,
                          ridge=RIDGE, target_fpr=TARGET_FPR)
    return axis, hf_id


def top_tokens(logits: torch.Tensor, tok, k: int = 30):
    """Return list of (token_str, logit) for top-k and bottom-k token ids."""
    top_idx = torch.topk(logits, k=k).indices.tolist()
    bot_idx = torch.topk(-logits, k=k).indices.tolist()
    def _dec(i):
        s = tok.decode([i]).strip()
        return s if s else tok.convert_ids_to_tokens(i)
    return {
        "positive": [(_dec(i), float(logits[i])) for i in top_idx],
        "negative": [(_dec(i), float(logits[i])) for i in bot_idx],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--top-k", type=int, default=30)
    args = ap.parse_args()

    print(f"\n=== Interpret {args.model} seed {args.seed} ===")
    t0 = time.time()
    axis, hf_id = build_axis_model(args.model, args.seed)
    print(f"axis refit ok  cos_di={axis.cos_di:+.4f}  ({time.time()-t0:.1f}s)")

    # Load just the LM head + tokenizer on CPU in fp32.
    print(f"Loading {hf_id} lm_head on CPU (fp32)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tok = AutoTokenizer.from_pretrained(hf_id, token=token)
    t0 = time.time()
    # Load to CPU; we only touch lm_head
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.float32, token=token, device_map="cpu"
    )
    W_U = model.get_output_embeddings().weight.detach().float()   # (V, H)
    if hasattr(model.model, "norm"):
        final_norm = model.model.norm        # RMSNorm for llama/qwen/mistral
    else:
        final_norm = None
    print(f"  W_U shape = {tuple(W_U.shape)}  (load {time.time()-t0:.1f}s)")

    # Apply final RMSNorm to each axis before projection, since layer-L activations
    # need a norm before becoming logits in a pre-norm transformer.
    def _normed(w):
        x = w.detach().float().unsqueeze(0)    # (1, H)
        if final_norm is not None:
            with torch.no_grad():
                x = final_norm(x)
        return x.squeeze(0)

    w_d = _normed(axis.w_direct)
    w_i = _normed(axis.w_indirect)

    logits_d = W_U @ w_d                       # (V,)
    logits_i = W_U @ w_i

    tops = {
        "w_direct":   top_tokens(logits_d, tok, k=args.top_k),
        "w_indirect": top_tokens(logits_i, tok, k=args.top_k),
    }

    out = {
        "model": args.model,
        "hf_id": hf_id,
        "seed": args.seed,
        "layer": MODELS[args.model][1],
        "cos_di": float(axis.cos_di),
        "tau_direct": float(axis.tau_direct),
        "tau_indirect": float(axis.tau_indirect),
        "w_norm": {
            "direct":   float(axis.w_direct.norm()),
            "indirect": float(axis.w_indirect.norm()),
        },
        "logits_stats": {
            "direct_std":   float(logits_d.std()),
            "indirect_std": float(logits_i.std()),
            # pearson correlation between two logit vectors
            "corr_d_i": float(((logits_d - logits_d.mean()) *
                               (logits_i - logits_i.mean())).sum() /
                              (logits_d.std() * logits_i.std() *
                               (len(logits_d) - 1) + 1e-12)),
        },
        "top_tokens": tops,
    }

    outp = result_path(f"{args.model}_seed{args.seed}_interpret")
    outp.write_text(json.dumps(out, indent=2))
    print(f"Wrote {outp}")

    # Print a compact view
    for ax in ("w_direct", "w_indirect"):
        print(f"\n--- {ax} top 15 ---")
        for t, v in tops[ax]["positive"][:15]:
            print(f"  {v:+.3f}  {t!r}")
        print(f"--- {ax} bottom 5 ---")
        for t, v in tops[ax]["negative"][:5]:
            print(f"  {v:+.3f}  {t!r}")


if __name__ == "__main__":
    main()
