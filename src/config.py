"""Paths, model registry, dataset registry. Single source of truth."""
import os
from pathlib import Path

PROJECT_ROOT = Path("/home/azureuser/projects/ExplanationdirectVsIndirectPaper")
NVME_ROOT    = Path("/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper")

# Read-only references to the shared data volume used by the esld project.
# We never write to these paths.
ESLD_HOME          = Path("/home/azureuser")
ZENITY_PARQUET     = ESLD_HOME / "zenity_testset.parquet"
XPIA_CSV           = ESLD_HOME / "dataset.csv"
ESLD_CACHE         = Path("/mnt/nvme/azureuser/esld_cache")

# Our outputs
ACT_DIR     = NVME_ROOT / "activations"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGS_DIR    = PROJECT_ROOT / "figs"
RUNS_DIR    = NVME_ROOT / "runs"
ACT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Model registry
# -----------------------------------------------------------------------------
# label -> (hf_id, probe_layer, num_layers, is_instruct)
# probe_layer is a "deep-but-not-final" layer — about 75-85% depth; same heuristic
# the original ESLD paper used (L30 of 32 for Llama-2-7B).
MODELS = {
    "llama-2-7b":       ("meta-llama/Llama-2-7b-chat-hf",     30, 32, True),
    "llama-2-7b-base":  ("meta-llama/Llama-2-7b-hf",          30, 32, False),
    "llama-3.1-8b":     ("meta-llama/Llama-3.1-8B-Instruct",  28, 32, True),
    "llama-3.1-8b-base":("meta-llama/Llama-3.1-8B",           28, 32, False),
    "qwen2.5-7b":       ("Qwen/Qwen2.5-7B-Instruct",          24, 28, True),
    "qwen2.5-7b-base":  ("Qwen/Qwen2.5-7B",                   24, 28, False),
    "qwen2-7b":         ("Qwen/Qwen2-7B-Instruct",            27, 28, True),
    "qwen2-7b-base":    ("Qwen/Qwen2-7B",                     27, 28, False),
    "mistral-7b-base":  ("mistralai/Mistral-7B-v0.3",         28, 32, False),
    "mistral-7b-base-v0.1": ("mistralai/Mistral-7B-v0.1",     28, 32, False),
    "mistral-7b-instruct-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", 28, 32, True),
    "qwen2.5-1.5b":     ("Qwen/Qwen2.5-1.5B-Instruct",        24, 28, True),
    "qwen2.5-3b":       ("Qwen/Qwen2.5-3B-Instruct",          30, 36, True),
    "qwen2.5-14b":      ("Qwen/Qwen2.5-14B-Instruct",         40, 48, True),
}

# -----------------------------------------------------------------------------
# Dataset splits config (mirrors esld_run.py and esld_full_eval.py)
# -----------------------------------------------------------------------------
SEED                    = 42
N_TRAIN_PER_CLASS_Z     = 4000
N_VAL_PER_CLASS_Z       = 1000
N_TEST_PER_CLASS_Z      = 1000
N_TRAIN_INDIRECT        = 8000
N_VAL_PER_CLASS         = 1000

ZENITY_MAX_LENGTH       = 512
XPIA_MAX_LENGTH         = 1024
ZENITY_BATCH            = 32
XPIA_BATCH              = 16
CHECKPOINT_EVERY        = 2000

POOL                    = os.environ.get("POOL", "last4")
RIDGE                   = 0.1
TARGET_FPR              = 0.05


def act_path(model: str, dataset: str, split: str, layer: int = None, pool: str = POOL) -> Path:
    """Canonical path for cached activation tensors."""
    layer = layer if layer is not None else MODELS[model][1]
    return ACT_DIR / f"{model}_{pool}_L{layer}_{dataset}_{split}.pt"


def result_path(name: str) -> Path:
    return RESULTS_DIR / f"{name}.json"
