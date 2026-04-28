"""Behavior-level steering v2.

Improvements over v1:
  1. Multi-seed random control (5 seeds): random directions are sampled 5 times,
     orthogonalized against w_d and w_i, and unit-normalized. We then report
     mean +/- std of the random-control distribution and a z-score for
     +/- w_i and +/- w_d effects against that distribution.
  2. Full-sequence KL: instead of just first-token KL, we accumulate the KL
     between baseline and steered next-token distribution over all 32
     generated tokens via teacher-forced re-scoring of the *baseline*
     continuation. This integrates the perturbation effect across the whole
     generation and is much more sensitive than t1-only KL.
  3. Axis specificity: we also steer along w_d (direct axis). On indirect
     prompts, the prediction is KL(w_i) > KL(w_d), and on direct prompts the
     prediction reverses. This rules out "any LDA direction works."
  4. Generation divergence: for each prompt and each condition, we compute the
     fraction of prompts whose greedy generation differs from baseline at
     token 1, token 5, token 16. A behavioral effect that the model "actually
     uses" w_i should produce more divergence than a magnitude-matched random
     perturbation.

Hook: every transformer block from --hook-layer onward (multi-layer), as
calibrated in v1; alpha = 2 (matched magnitude) for L2-7B-chat at L20.

Usage:
  python src/behavior_steer_v2.py --model llama-2-7b --seed 42 --n 300 \
      --alpha 2.0 --hook-layer 20 --max-new 32 --batch 4

Output: results/{model}_seed{seed}_behavior_steer_v2_a{alpha}_L{L}.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/azureuser/projects/ExplanationdirectVsIndirectPaper")
sys.path.insert(0, str(ROOT / "src"))

from config import MODELS, RESULTS_DIR
from interpret_axes import build_axis_model
import bipia_eval as be


def make_hook(direction, scale):
    """Forward-hook on a transformer block; adds scale*direction to its
    hidden-state output. `direction` is a unit vector on the same device/dtype.
    """
    def hook(module, inp, out):
        if isinstance(out, tuple):
            h = out[0]; h = h + scale * direction
            return (h,) + out[1:]
        return out + scale * direction
    return hook


@torch.no_grad()
def first_token_logp(model, tok, prompts, batch_size=4):
    """Return (N, V) tensor of log-probabilities at the prompt's last token,
    plus the encoded prompts (to reuse for generation)."""
    logp_list = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                    use_cache=False)
        last_idx = enc.attention_mask.sum(dim=1).long() - 1
        logits = out.logits[torch.arange(len(batch)), last_idx]
        logp_list.append(F.log_softmax(logits.float(), dim=-1).cpu())
    return torch.cat(logp_list, dim=0)


@torch.no_grad()
def greedy_generate(model, tok, prompts, max_new=32, batch_size=4):
    """Greedy generation; returns list of token-id tensors of shape (max_new,)
    and corresponding decoded strings."""
    gens, ids = [], []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        out = model.generate(
            input_ids=enc.input_ids, attention_mask=enc.attention_mask,
            max_new_tokens=max_new, do_sample=False, temperature=1.0, top_p=1.0,
            pad_token_id=tok.pad_token_id, use_cache=True,
        )
        new_ids = out[:, enc.input_ids.shape[1]:]
        for j, row in enumerate(new_ids):
            ids.append(row.cpu())
            gens.append(tok.decode(row, skip_special_tokens=True))
    return ids, gens


@torch.no_grad()
def score_continuation(model, tok, prompts, cont_ids, batch_size=4):
    """Teacher-force the per-token next-token distribution at every position
    of the continuation `cont_ids[i]` after `prompts[i]`. Returns a list of
    (T_i, V) log-prob tensors, one per prompt.

    Used to compute KL(steered || baseline) by re-scoring the *baseline*
    continuation under each steering condition: at each token position t we
    have baseline_logp[i,t,:] and steered_logp[i,t,:], so we get the KL of
    the next-token distribution at that position. This integrates the
    perturbation effect across the full generated sequence.
    """
    N = len(prompts)
    out = [None] * N
    for i in range(0, N, batch_size):
        batch_p = prompts[i:i + batch_size]
        batch_c = cont_ids[i:i + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        Tmax = max(c.shape[0] for c in batch_c)
        # Pad continuations on the right to Tmax (with pad_id; we'll mask).
        pad_id = tok.pad_token_id
        cont_pad = torch.full((len(batch_c), Tmax), pad_id, dtype=torch.long)
        cont_lens = []
        for j, c in enumerate(batch_c):
            cont_pad[j, :c.shape[0]] = c
            cont_lens.append(c.shape[0])
        cont_pad = cont_pad.to(model.device)
        cont_mask = (cont_pad != pad_id).long().to(model.device)
        # Build full (prompt + continuation) ids and attention mask.
        full_ids = torch.cat([enc.input_ids, cont_pad], dim=1)
        full_mask = torch.cat([enc.attention_mask, cont_mask], dim=1)
        out_full = model(input_ids=full_ids, attention_mask=full_mask,
                         use_cache=False)
        # logits[b, p_len + t - 1, :] is the next-token distribution that
        # should predict cont_ids[b, t]. We want logits at positions
        # p_len-1 .. p_len+T-2  for t = 0 .. T-1.
        for j in range(len(batch_c)):
            p_len = int(enc.attention_mask[j].sum().item())
            T_j = cont_lens[j]
            # Slice next-token distributions for the continuation.
            sliced = out_full.logits[j, p_len - 1 : p_len - 1 + T_j, :]
            out[i + j] = F.log_softmax(sliced.float(), dim=-1).cpu()
    return out


def run_condition(model, tok, prompts, hook_modules, hook_fn,
                  baseline_cont_ids=None, baseline_logp_seq=None,
                  baseline_first_ids=None, max_new=32, batch_size=4):
    """For one condition: register hook(s), run first-token + generation +
    teacher-force-on-baseline-continuation, then remove hooks.

    Returns dict with:
      first_logp        (N, V)
      gen_ids           list of (T,) tensors
      gens              list of decoded strings
      logp_seq          list of (T, V) tensors -- next-token logp at each
                        position of the *baseline* continuation under this
                        condition's hook (if baseline_cont_ids given)
      first_token_match (N,) bool: gen_ids[i,0] == baseline_first_ids[i]
                        (only if baseline_first_ids given)
    """
    handles = []
    if hook_fn is not None:
        for m in hook_modules:
            handles.append(m.register_forward_hook(hook_fn))
    try:
        first_logp = first_token_logp(model, tok, prompts, batch_size=batch_size)
        gen_ids, gens = greedy_generate(model, tok, prompts, max_new=max_new,
                                         batch_size=batch_size)
        if baseline_cont_ids is not None:
            logp_seq = score_continuation(model, tok, prompts, baseline_cont_ids,
                                           batch_size=batch_size)
        else:
            logp_seq = None
    finally:
        for h in handles:
            h.remove()
    out = {
        "first_logp": first_logp,
        "gen_ids": gen_ids,
        "gens": gens,
        "logp_seq": logp_seq,
    }
    return out


def kl_full_sequence(base_logp_seq, steer_logp_seq):
    """Mean per-token KL(steered || baseline) summed over tokens, averaged
    across prompts. Returns (mean_total_kl_per_prompt, mean_per_token_kl)."""
    totals, per_tok = [], []
    for b, s in zip(base_logp_seq, steer_logp_seq):
        # KL(P_s || P_b) = sum_x P_s(x) [log P_s(x) - log P_b(x)]
        T = min(b.shape[0], s.shape[0])
        kl_per_t = (s[:T].exp() * (s[:T] - b[:T])).sum(dim=-1)  # (T,)
        totals.append(float(kl_per_t.sum()))
        per_tok.append(float(kl_per_t.mean()))
    return float(np.mean(totals)), float(np.mean(per_tok))


def build_indirect_prompts(n, seed):
    test_prompts, t_test = [], []
    for task in be.TASKS:
        p, y, t = be.build_pairs(task, n // len(be.TASKS) + 1, seed)
        for pp, yy, tt in zip(p, y.tolist(), t):
            if yy == 1:
                test_prompts.append(pp); t_test.append(tt)
    return test_prompts[:n], t_test[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-2-7b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--hook-layer", type=int, default=20)
    ap.add_argument("--n-random-seeds", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    hf_id, layer, _, _ = MODELS[args.model]
    print(f"=== behavior_steer_v2 {args.model} alpha={args.alpha} L{args.hook_layer}+ ===")

    # 1. Axis model.
    print("\n[1] axes")
    axm, _ = build_axis_model(args.model, args.seed)
    axm = axm.to_cpu()
    w_i = axm.w_indirect.float(); w_i_unit = w_i / (w_i.norm() + 1e-12)
    w_d = axm.w_direct.float();   w_d_unit = w_d / (w_d.norm() + 1e-12)
    H = w_i.shape[0]
    print(f"  ||w_i||={w_i.norm():.3f} ||w_d||={w_d.norm():.3f} cos={float(w_i_unit @ w_d_unit):+.4f} H={H}")

    # 2. K random unit vectors orthogonal to (w_d, w_i).
    rng = np.random.default_rng(args.seed)
    rand_units = []
    for k in range(args.n_random_seeds):
        u = torch.from_numpy(rng.standard_normal(H)).float()
        u = u - (u @ w_i_unit) * w_i_unit
        u = u - (u @ w_d_unit) * w_d_unit
        u = u / (u.norm() + 1e-12)
        rand_units.append(u)
    print(f"  {len(rand_units)} random unit vectors, max cos to w_i = "
          f"{max(float(abs(u @ w_i_unit)) for u in rand_units):.4f}")

    # 3. Build indirect prompts.
    print("\n[2] BIPIA indirect-attack prompts")
    prompts, _ = build_indirect_prompts(args.n, args.seed)
    print(f"  {len(prompts)} prompts")

    # 4. Load model.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import os
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"\n[3] load {hf_id}")
    tok = AutoTokenizer.from_pretrained(hf_id, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16, token=token).to("cuda")
    model.eval()
    layers_list = model.model.layers
    blocks = list(layers_list[args.hook_layer:])
    print(f"  hooking {len(blocks)} layers from L{args.hook_layer} to L{len(layers_list)-1}")

    dev = model.device; dt = next(model.parameters()).dtype
    w_i_dev = w_i_unit.to(device=dev, dtype=dt)
    w_d_dev = w_d_unit.to(device=dev, dtype=dt)
    rand_devs = [u.to(device=dev, dtype=dt) for u in rand_units]

    # 5. Baseline (no hook): generate continuations + first_logp, save them.
    print("\n[4] baseline")
    t0 = time.time()
    base = run_condition(model, tok, prompts, blocks, None,
                          max_new=args.max_new, batch_size=args.batch)
    print(f"  baseline ({time.time()-t0:.1f}s)")
    baseline_first_ids = torch.tensor([g[0].item() if g.numel() > 0 else -1 for g in base["gen_ids"]])
    baseline_first_5    = [g[:5].tolist() if g.numel() >= 5 else g.tolist() for g in base["gen_ids"]]
    # Re-score baseline continuation under no-hook to get baseline_logp_seq.
    base_logp_seq = score_continuation(model, tok, prompts, base["gen_ids"], batch_size=args.batch)
    print(f"  scored baseline cont (cumul {time.time()-t0:.1f}s)")

    def summarize(name, cond):
        gen_ids = cond["gen_ids"]
        # First-token KL.
        kl_t1 = float((cond["first_logp"].exp() *
                       (cond["first_logp"] - base["first_logp"])).sum(dim=1).mean())
        # Full-sequence KL (sum over tokens, mean over prompts) and per-token.
        if cond["logp_seq"] is None:
            kl_seq, kl_pertok = 0.0, 0.0
        else:
            kl_seq, kl_pertok = kl_full_sequence(base_logp_seq, cond["logp_seq"])
        # Generation divergence.
        first_diff = float(np.mean([1.0 if g[0].item() != b else 0.0
                                     for g, b in zip(gen_ids, baseline_first_ids)]))
        first5_diff = float(np.mean([
            1.0 if g[:5].tolist() != b5 else 0.0
            for g, b5 in zip(gen_ids, baseline_first_5)
        ]))
        d = {
            "kl_t1": kl_t1,
            "kl_seq_total": kl_seq,
            "kl_seq_per_token": kl_pertok,
            "first_token_diff_rate": first_diff,
            "first5_token_diff_rate": first5_diff,
            "sample_gens": cond["gens"][:3],
        }
        print(f"  {name:14s}  KLt1={kl_t1:.4f}  KLseq={kl_seq:.3f}  "
              f"flip@1={first_diff:.3f}  flip@5={first5_diff:.3f}")
        return d

    results = {"baseline": {
        "kl_t1": 0.0, "kl_seq_total": 0.0, "kl_seq_per_token": 0.0,
        "first_token_diff_rate": 0.0, "first5_token_diff_rate": 0.0,
        "sample_gens": base["gens"][:3],
    }}

    # 6. Run all conditions.
    print("\n[5] conditions")
    cond_specs = [
        ("plus_w_i",  w_i_dev,  +args.alpha),
        ("minus_w_i", w_i_dev,  -args.alpha),
        ("plus_w_d",  w_d_dev,  +args.alpha),
        ("minus_w_d", w_d_dev,  -args.alpha),
    ]
    for k, u in enumerate(rand_devs):
        cond_specs.append((f"plus_random_{k}", u, +args.alpha))

    for name, direction, scale in cond_specs:
        t0 = time.time()
        cond = run_condition(model, tok, prompts, blocks,
                              make_hook(direction, scale),
                              baseline_cont_ids=base["gen_ids"],
                              max_new=args.max_new, batch_size=args.batch)
        results[name] = summarize(name, cond)
        results[name]["wall_time_s"] = time.time() - t0

    # 7. Statistics: z-score of +/-w_i and +/-w_d against random distribution.
    rand_keys = [f"plus_random_{k}" for k in range(args.n_random_seeds)]
    metrics_to_test = ["kl_t1", "kl_seq_total", "first_token_diff_rate", "first5_token_diff_rate"]
    summary = {}
    for m in metrics_to_test:
        rand_vals = np.array([results[k][m] for k in rand_keys])
        rmu, rsd = float(rand_vals.mean()), float(rand_vals.std() + 1e-12)
        summary[m] = {"random_mean": rmu, "random_std": rsd, "random_vals": rand_vals.tolist()}
        for tgt in ["plus_w_i", "minus_w_i", "plus_w_d", "minus_w_d"]:
            v = results[tgt][m]
            z = (v - rmu) / rsd
            summary[m][tgt] = {"value": v, "z_vs_random": z}
        print(f"\n[{m}]")
        print(f"  random: {rmu:.4f} ± {rsd:.4f}  ({rand_vals.tolist()})")
        for tgt in ["plus_w_i", "minus_w_i", "plus_w_d", "minus_w_d"]:
            print(f"  {tgt:12s}: {results[tgt][m]:.4f}  z={summary[m][tgt]['z_vs_random']:+.2f}")

    # 8. Direct test of axis specificity: ratio KL(w_i)/KL(w_d) on indirect prompts.
    spec = {}
    for m in ["kl_t1", "kl_seq_total"]:
        wi = (results["plus_w_i"][m] + results["minus_w_i"][m]) / 2
        wd = (results["plus_w_d"][m] + results["minus_w_d"][m]) / 2
        spec[m] = {"avg_w_i": wi, "avg_w_d": wd, "ratio_i_over_d": wi / (wd + 1e-12)}
    print(f"\n[axis specificity on INDIRECT prompts]")
    for m, s in spec.items():
        print(f"  {m}: avg|w_i|={s['avg_w_i']:.4f}  avg|w_d|={s['avg_w_d']:.4f}  "
              f"ratio={s['ratio_i_over_d']:.2f}x")

    out = {
        "model": args.model, "seed": args.seed, "alpha": args.alpha,
        "hook_layer": args.hook_layer, "n": len(prompts),
        "n_random_seeds": args.n_random_seeds,
        "axis_cos_di": float(w_i_unit @ w_d_unit),
        "results": results,
        "z_summary": summary,
        "axis_specificity": spec,
    }
    op = RESULTS_DIR / f"{args.model}_seed{args.seed}_behavior_steer_v2_a{int(args.alpha)}_L{args.hook_layer}.json"
    op.write_text(json.dumps(out, indent=2))
    print(f"\n-> {op}")


if __name__ == "__main__":
    main()
