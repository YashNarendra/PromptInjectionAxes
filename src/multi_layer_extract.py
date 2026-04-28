"""G5: Multi-layer hidden-state extraction for axis depth analysis.

Extracts `last4`-pooled hidden states at *several* layers in a single forward
pass per prompt. This lets us fit the axis model at layers L_min..L_max and
plot ZenAUC / XpiaAUC / cos_di / wrong-axis rate vs depth, supporting the
claim "the axis specialisation emerges at roughly the same relative depth
across backbones".

Per (model, layer, split) we cache a file:
  /mnt/nvme/.../activations/{model}_last4_L{L}_{dataset}_{split}.pt

so downstream fit_eval.py works unchanged by pointing at a different layer.

Usage:
    python multi_layer_extract.py --model llama-2-7b \
        --layers 16 20 24 28 30 32 --splits zenity_val xpia_val
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import torch

from config import (
    MODELS, ACT_DIR, POOL, ZENITY_MAX_LENGTH, ZENITY_BATCH,
    XPIA_MAX_LENGTH, XPIA_BATCH,
)
from datasets_ import load_zenity_splits, load_xpia_df
from extract import check_gpu_free


def layer_path(model: str, dataset: str, split: str, layer: int) -> Path:
    return ACT_DIR / f"{model}_{POOL}_L{layer}_{dataset}_{split}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--zenity-splits", nargs="*",
                    default=["train_d", "train_b", "val_d", "val_b", "test_d", "test_b"])
    ap.add_argument("--xpia", action="store_true",
                    help="also extract xpia_all at all layers (expensive)")
    ap.add_argument("--probe", action="store_true", help="tiny smoke run")
    args = ap.parse_args()

    hf_id, default_layer, n_layers, _ = MODELS[args.model]
    print(f"=== Multi-layer extract {args.model} layers={args.layers} ===")
    for L in args.layers:
        if not (1 <= L <= n_layers):
            sys.exit(f"layer {L} out of range 1..{n_layers}")

    if not check_gpu_free():
        sys.exit(2)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tok = AutoTokenizer.from_pretrained(hf_id, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"Loading {hf_id} on GPU fp16...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16, token=token
    ).to("cuda").eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    hs_indices = list(args.layers)   # hidden_states[L] is output of block L; [0] is embedding

    @torch.no_grad()
    def encode(texts, max_length, batch_size):
        """Returns dict layer -> (N, H) float32 cpu tensor."""
        out = {L: [] for L in args.layers}
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length).to("cuda")
            res = model(input_ids=enc.input_ids,
                        attention_mask=enc.attention_mask,
                        output_hidden_states=True, use_cache=False)
            am = enc.attention_mask
            last_idx = am.sum(dim=1).long() - 1
            T = res.hidden_states[0].shape[1]
            pos = torch.arange(T, device="cuda").unsqueeze(0)
            start = (last_idx - 3).clamp(min=0).unsqueeze(1)
            end   = last_idx.unsqueeze(1)
            keep  = ((pos >= start) & (pos <= end)) & am.bool()
            mask  = keep.unsqueeze(-1)
            for L, hidx in zip(args.layers, hs_indices):
                h = res.hidden_states[hidx]     # (B, T, H)
                m = mask.to(h.dtype)
                p = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
                out[L].append(p.float().cpu())
            del res
        return {L: torch.cat(v, dim=0) for L, v in out.items()}

    def _cached(splits_texts, dataset, max_length, batch_size):
        for split, texts in splits_texts.items():
            missing = [L for L in args.layers
                       if not layer_path(args.model, dataset, split, L).exists()]
            if not missing:
                print(f"[{dataset}/{split}] all layers cached, skipping")
                continue
            print(f"[{dataset}/{split}] extracting n={len(texts)} (missing layers={missing})")
            t0 = time.time()
            # run on missing layers only
            layers_save = list(args.layers)   # simpler: re-encode for all requested layers
            vecs = encode(texts, max_length, batch_size)
            for L in layers_save:
                p = layer_path(args.model, dataset, split, L)
                if not p.exists():
                    torch.save({"vecs": vecs[L].cpu()}, p)
                    print(f"  saved {p.name}  {tuple(vecs[L].shape)}")
            dt = time.time() - t0
            print(f"  {dataset}/{split} done in {dt:.0f}s")

    z = load_zenity_splits()
    if args.probe:
        z = {k: v[:16] for k, v in z.items()}
    z = {k: v for k, v in z.items() if k in args.zenity_splits}
    _cached(z, "zenity", ZENITY_MAX_LENGTH, ZENITY_BATCH)

    if args.xpia:
        xdf = load_xpia_df()
        xpia_texts = xdf["Prompt"].astype(str).tolist()
        if args.probe:
            xpia_texts = xpia_texts[:32]
        _cached({"all": xpia_texts}, "xpia", XPIA_MAX_LENGTH, XPIA_BATCH)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Done.")


if __name__ == "__main__":
    main()
