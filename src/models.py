"""Thin wrapper around HF causal LMs — prefill-only forward pass, hidden-state pooling.

Works for any causal LM with hidden_states=True. Handles both:
  - pre-norm models with 32/28 blocks (Llama / Mistral / Qwen2.5)
  - tokenisers with / without a pad token

Pool: 'last4' (mean of final four valid tokens) or 'last' (final valid token).
"""
from __future__ import annotations

import gc
import time
import os
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Scout:
    def __init__(self, model_id: str, layer: int, pool: str = "last4",
                 device: Optional[str] = None, dtype: Optional[torch.dtype] = None):
        self.model_id = model_id
        self.layer    = layer
        self.pool     = pool
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.tok = AutoTokenizer.from_pretrained(model_id, token=token)
        if self.tok.pad_token is None:
            # left-padding is fine for prefill; we still use right-padding + last_idx mask.
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, token=token
        ).to(self.device)
        self.model.eval()
        # hidden_states[0] = embeddings; hidden_states[k] = output of block k-1.
        # We use the convention "probe layer L" = output of block L (i.e., index L+1).
        self._hs_index = layer + 1

    def cleanup(self):
        del self.model, self.tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_batch(self, texts, max_length: int) -> torch.Tensor:
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=max_length).to(self.device)
        out = self.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         output_hidden_states=True, use_cache=False)
        h = out.hidden_states[self._hs_index]            # (B, T, H)
        am = enc.attention_mask                          # (B, T)
        last_idx = am.sum(dim=1).long() - 1              # last valid token index per row

        if self.pool == "last4":
            T = h.shape[1]
            pos = torch.arange(T, device=h.device).unsqueeze(0)
            start = (last_idx - 3).clamp(min=0).unsqueeze(1)
            end   = last_idx.unsqueeze(1)
            keep  = ((pos >= start) & (pos <= end)) & am.bool()
            mask  = keep.unsqueeze(-1).to(h.dtype)
            p     = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        elif self.pool in ("last", "last1"):
            p = h[torch.arange(h.shape[0]), last_idx]
        elif self.pool == "last8":
            T = h.shape[1]
            pos = torch.arange(T, device=h.device).unsqueeze(0)
            start = (last_idx - 7).clamp(min=0).unsqueeze(1)
            end   = last_idx.unsqueeze(1)
            keep  = ((pos >= start) & (pos <= end)) & am.bool()
            mask  = keep.unsqueeze(-1).to(h.dtype)
            p     = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        elif self.pool == "mean":
            mask = am.unsqueeze(-1).to(h.dtype)
            p = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            raise ValueError(f"unknown pool: {self.pool}")

        return p.float().cpu()

    def extract_with_checkpoint(self, texts, max_length: int, batch_size: int,
                                 ckpt_path, desc: str = "") -> torch.Tensor:
        """Extract with resume-from-checkpoint. Identical semantics to the esld helper
        but packaged on the Scout class so ablation code can reuse it."""
        from pathlib import Path
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        start_idx = 0
        prev = None
        if ckpt_path.exists():
            try:
                ck = torch.load(ckpt_path)
                if ck["done"] >= len(texts):
                    print(f"  [{desc}] fully cached ({len(texts)} rows)")
                    return ck["vecs"]
                start_idx = ck["done"]
                prev = ck["vecs"]
                print(f"  [{desc}] resuming from row {start_idx}/{len(texts)}")
            except Exception as e:
                print(f"  [{desc}] checkpoint load failed ({e}); starting fresh")

        CHECKPOINT_EVERY = 2000
        chunks = [prev] if prev is not None else []
        t0 = time.time()
        processed = 0
        for i in range(start_idx, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            V = self.encode_batch(batch, max_length=max_length)
            chunks.append(V)
            processed += len(batch)
            done = i + len(batch)
            if (i // batch_size) % 40 == 0:
                rate = (done - start_idx) / max(time.time() - t0 + 1e-9, 1)
                eta  = (len(texts) - done) / max(rate, 1e-9) / 60
                print(f"    [{desc}] {done}/{len(texts)} ({rate:.1f}/s, ETA {eta:.1f} min)", flush=True)
            if processed >= CHECKPOINT_EVERY or done == len(texts):
                V_cat = torch.cat(chunks, dim=0)
                torch.save({"done": done, "vecs": V_cat}, ckpt_path)
                chunks = [V_cat]
                processed = 0
        return torch.cat(chunks, dim=0)
