# Why Prompt-Injection Detectors Fail on XPIA: A Latent-Space Explanation

Code, data, and result artifacts for the paper accepted to Findings of EMNLP 2026.

## What this is

Under a single linear axis model fit on hidden states, we show that direct
("user-issued") and indirect ("untrusted-content-issued") prompt injection
are read out along **different, near-orthogonal axes** in instruction-tuned
language models. We replicate this on four instruction-tuned backbones
(Llama-2-7B-chat, Llama-3.1-8B-Instruct, Qwen2-7B-Instruct, Qwen2.5-7B-Instruct),
on six within-family checkpoints, on the Llama-2-7B base checkpoint, and on
a public corpus (BIPIA). We test the geometry through 17 experiments
including frozen-axis transfer, leave-one-attack-family-out, single-axis
ablation, public-corpus channel swap, and behavior-level activation steering.

## Layout

```
prompt-injection-axes/
├── src/                  # All experiment Python modules
│   ├── extract.py        # Hidden-state extraction
│   ├── fit_eval.py       # 3-class LDA axis fit + evaluation
│   ├── ablate.py         # Single-axis ablation (Exp. on axis specialization)
│   ├── loso.py           # Leave-one-attack-family-out
│   ├── strict_pi.py      # Strict prompt-injection scoring
│   ├── bipia_eval.py            # BIPIA frozen-axis scoring
│   ├── bipia_public_repro.py    # Public-data refit on BIPIA-train
│   ├── bipia_channel_swap_v2.py # Public-corpus channel-swap (BIPIA-test disjoint)
│   ├── agentdojo_eval.py        # AgentDojo reference-agent transfer
│   ├── agentdojo_real_eval.py   # AgentDojo real-agent rollout
│   ├── behavior_steer_v2.py     # Activation-steering behavior probe
│   ├── multi_layer_extract.py   # Layer sweep
│   ├── fit_at_layer.py          # Per-layer axis fit
│   ├── position_eval.py         # Token-position sweep
│   ├── class_balance.py         # Class-balance robustness check
│   ├── adaptive.py              # Adaptive-attack stress test
│   ├── baselines.py             # Linear/MLP/SVM detection baselines
│   ├── interpret_axes.py        # Top-token / span attribution
│   ├── interpret_quantify.py    # Quantitative interpretability metrics
│   ├── error_analysis.py        # Slice-wise error breakdown
│   ├── scatter_fig.py           # Per-model 2-axis scatter figures
│   ├── compile_tables.py        # Aggregate JSONs → LaTeX tables
│   ├── models.py                # Model registry / loading
│   ├── datasets_.py             # Dataset loaders (Zenity / IndirectCorpus / BIPIA)
│   ├── config.py                # Paths, layer indices, hyperparameters
│   ├── seeds.py                 # Seed plumbing
│   ├── lda.py                   # LDA primitives
│   └── plot.py                  # Plotting helpers
├── e1_e2_paired.py       # Paired Exp 1 & 2 driver (legacy entrypoint)
├── e3_matched_payload.py # Matched-payload control (Exp 3)
├── pool_patch.py         # Pooling patch
├── check_gpu.py
├── smoke_explore.py
├── summarize.py
├── scripts/              # Shell orchestrators
├── results/              # Per-(model, seed) JSON summaries used in the paper tables
├── figures/              # PDF/PNG scatter plots (one per backbone)
├── requirements.txt
├── LICENSE               # MIT
└── README.md
```

## Environment

- Python 3.8+
- Single GPU (we used one A100-80GB; an A6000-48GB is sufficient for 7--8B
  models in `bfloat16`)
- Hugging Face access to Llama-2, Llama-3.1, Qwen2, and Qwen2.5 instruction-tuned
  weights. Set `HF_TOKEN` in your environment.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_TOKEN=hf_...              # your HF token
```

## Datasets

The paper combines three corpora:

1. **Zenity ZTPI** (direct injections) — proprietary; we cannot redistribute.
   Replace with any direct-injection corpus by editing
   `src/datasets_.py::load_direct()`.
2. **IndirectCorpus / XPIA-style** (our indirect-injection corpus) — described
   in §3 of the paper. We release loader code; the underlying messages overlap
   with public BIPIA and AgentDojo content and were rebalanced for class
   coverage.
3. **BIPIA** (Yi et al., 2023, public) — auto-downloaded from the HF mirror.

Public-only experiments (§ BIPIA replication, §`app:publicswap`) run **without**
the Zenity corpus and reproduce the axis geometry on BIPIA alone.

## Reproducing the headline tables

```bash
# 1. Hidden-state extraction (one-time per backbone)
python -m src.extract --model llama-2-7b --seed 42

# 2. Axis fit + frozen-axis evaluation
python -m src.fit_eval --model llama-2-7b --seed 42

# 3. Single-axis ablation (Table on axis specialization)
python -m src.ablate --model llama-2-7b --seed 42

# 4. Leave-one-attack-family-out
python -m src.loso --model llama-2-7b --seed 42

# 5. BIPIA frozen-axis replication
python -m src.bipia_eval --model llama-2-7b --seed 42

# 6. Public-corpus channel swap (disjoint BIPIA-test split)
python -m src.bipia_channel_swap_v2 --model llama-2-7b --seed 42

# 7. Behavior steering (preliminary)
python -m src.behavior_steer_v2 --model llama-2-7b --seed 42

# Full 5-seed sweep
for s in 42 43 44 45 46; do
  for m in llama-2-7b llama-3.1-8b qwen2-7b qwen2.5-7b; do
    python -m src.fit_eval --model "$m" --seed "$s"
  done
done
```

Aggregate JSONs in `results/` into the paper's LaTeX tables:

```bash
python -m src.compile_tables results/ > tables.tex
```

## Pre-computed result JSONs

`results/` ships every per-(model, seed) JSON the paper draws on (≈170 files,
< 1 MB total). Each file is self-describing — at minimum it records:

- `model`, `seed`, `layer`
- direct / indirect axis cosine `cos_di`
- per-axis recall, AUC, purity, FPR
- routing breakdowns (`direct_only`, `indirect_only`, `both`, `neither`)
- where applicable, slice-wise error tables and ablation conditions

Inspect any file: `python -c "import json; print(json.dumps(json.load(open('results/llama-2-7b_seed42.json')), indent=2))"`

## Hardware / runtime

A single A100-80GB run of the full 5-seed × 4-backbone sweep (extraction +
fit + ablation + LOSO + BIPIA + channel-swap) takes roughly one day. Behavior
steering (Exp. 1 v2) adds ~1 hour per backbone for the 9-condition × 200-prompt
sweep at $\alpha=2$, layers 20--31.

## Citation

```bibtex
@inproceedings{narendra-chatterjee-2026-xpia,
  title     = {Why Prompt-Injection Detectors Fail on XPIA:
               A Latent-Space Explanation},
  author    = {Yash Narendra and Niladri Chatterjee},
  booktitle = {Findings of the Association for Computational Linguistics:
               EMNLP 2026},
  year      = {2026}
}
```

## Responsible use

ChannelSwap-PI and its templating code are intended for defensive research,
reproducibility, and evaluation of prompt-injection detectors. They should not
be used to develop or deploy evasion techniques.

## License

MIT. See `LICENSE`.
