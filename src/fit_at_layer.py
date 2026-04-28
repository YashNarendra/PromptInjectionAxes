"""Run fit_eval.eval_one at a non-default layer by monkey-patching MODELS."""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import MODELS, result_path
import fit_eval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    hf, L0, n, instr = MODELS[args.model]
    MODELS[args.model] = (hf, args.layer, n, instr)
    fit_eval.MODELS[args.model] = MODELS[args.model]

    t0 = time.time()
    out = fit_eval.eval_one(args.model, args.seed)
    out["wall_seconds"] = time.time() - t0
    out["override_layer"] = args.layer
    outpath = Path(args.out) if args.out else result_path(f"{args.model}_seed{args.seed}_L{args.layer}")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2))
    print(f"Wrote {outpath}")
    a = out["axis_model"]; d = out["direct_only"]
    print(f"  [{args.model} L{args.layer} s{args.seed}] "
          f"ZenAUC={d['zenity_auc']:.3f} XpiaAUC={d['xpia_auc']:.3f} "
          f"cos={a['cos_di']:.3f} wrongAxis={a['wrong_axis_rate']*100:.2f}% "
          f"CombAUC={a['combined_auc']:.3f}")

if __name__ == "__main__":
    main()
