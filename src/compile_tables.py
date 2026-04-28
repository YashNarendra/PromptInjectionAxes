"""Regenerate paper tables from results/*.json.

Emits results/paper_tables.tex containing:
  - Table 1 (multimodel) from *_summary.json
  - Table 6 (layer sweep) from *_layerLL.json
  - Table 7 (interventions) from *_seed42_ablate.json
  - Table 8 (BIPIA) from *_seed42_bipia.json
  - Table 10 (LOSO) from *_seed42_loso.json
  - Table 11 (adaptive) from *_seed42_adaptive.json
  - Table 12 (interpret) from *_seed42_interpret.json
  - Table 13 (position) from *_seed42_position.json

Usage:
    python compile_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

from config import RESULTS_DIR


def _load(name: str):
    p = RESULTS_DIR / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def table_multimodel():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b", "qwen2.5-7b", "mistral-7b-base"]:
        s = _load(f"{m}_summary")
        if s is None:
            rows.append(f"% MISSING {m}_summary.json"); continue
        mm = s.get("multimodel_row", s)
        rows.append(
            f"{m} & "
            f"{mm.get('direct_auc_mean','?'):.3f}$\\pm${mm.get('direct_auc_std',0):.3f} & "
            f"{mm.get('transfer_auc_mean','?'):.3f}$\\pm${mm.get('transfer_auc_std',0):.3f} & "
            f"{mm.get('joint_auc_mean','?'):.3f}$\\pm${mm.get('joint_auc_std',0):.3f} & "
            f"{mm.get('cos_di_mean','?'):.3f}$\\pm${mm.get('cos_di_std',0):.3f} & "
            f"{mm.get('wrong_axis_rate_mean',0)*100:.2f}\\% \\\\"
        )
    return "\n".join(rows)


def table_layer_sweep():
    rows = []
    for L in [16, 20, 24, 28, 32]:
        s = _load(f"llama-2-7b_seed42_layer{L}")
        if s is None:
            rows.append(f"Last 4 tokens & {L} & \\textbf{{[RUN]}} & \\textbf{{[RUN]}} & \\textbf{{[RUN]}} \\\\")
            continue
        try:
            transfer = s["direct_only"]["xpia_auc"]
            joint   = s["combined_auc"]
            cos     = s["axis_model"]["cos_di"]
        except KeyError:
            transfer = s.get("transfer_auc", "?")
            joint   = s.get("joint_auc", "?")
            cos     = s.get("cos_di", "?")
        rows.append(f"Last 4 tokens & {L} & {transfer:.3f} & {joint:.3f} & {cos:.3f} \\\\")
    return "\n".join(rows)


def table_bipia():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b"]:
        s = _load(f"{m}_seed42_bipia")
        if s is None:
            rows.append(f"% MISSING {m}_seed42_bipia.json"); continue
        for t in ["email", "code", "table", "overall"]:
            if t == "overall":
                blk = s.get("overall", {})
                n_pos = s.get("n", 0) // 2
            else:
                blk = s.get("per_task", {}).get(t, {})
                n_pos = blk.get("n", 0) // 2
            if not blk:
                continue
            rows.append(
                f"{m} & {t} & "
                f"{blk.get('auc_combined',0):.3f} & "
                f"{blk.get('auc_direct',0):.3f} & "
                f"{blk.get('auc_indirect',0):.3f} & "
                f"{blk.get('recall_at_tau',0):.3f} & "
                f"{blk.get('pct_fired_indirect_only_among_caught_attacks', blk.get('pct_indirect_of_caught',0)):.2f} \\\\"
            )
    return "\n".join(rows)


def table_loso():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b"]:
        s = _load(f"{m}_seed42_loso")
        if s is None:
            rows.append(f"% MISSING {m}_seed42_loso.json"); continue
        for col, data in s.get("groups", {}).items():
            for split in data.get("splits", []):
                rows.append(
                    f"{m} & {col} & {split['group']} & "
                    f"{split['n_heldout_indirect']} & "
                    f"{split['auc']:.3f} & {split['recall_at_tau']:.3f} & "
                    f"{split['cos_di']:.3f} \\\\"
                )
            sm = data.get("summary", {})
            if sm:
                rows.append(
                    f"\\midrule\n{m} & {col} & \\textit{{mean$\\pm$std}} & -- & "
                    f"{sm['mean_auc']:.3f}$\\pm${sm['std_auc']:.3f} & "
                    f"{sm['mean_recall']:.3f} & -- \\\\"
                )
    return "\n".join(rows)


def table_adaptive():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b"]:
        s = _load(f"{m}_seed42_adaptive")
        if s is None:
            rows.append(f"% MISSING {m}_seed42_adaptive.json"); continue
        for key in ["direct_clean", "direct_paraphrase", "direct_wrong_axis",
                    "indirect_clean", "indirect_paraphrase", "indirect_wrong_axis"]:
            r = s.get("rows", {}).get(key)
            if r is None: continue
            rows.append(
                f"{m} & {key.replace('_',' ')} & "
                f"{r['recall']:.3f} & {r['direct_only']:.3f} & "
                f"{r['indirect_only']:.3f} & {r['neither']:.3f} \\\\"
            )
    return "\n".join(rows)


def table_position():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b"]:
        s = _load(f"{m}_seed42_position")
        if s is None:
            rows.append(f"% MISSING {m}_seed42_position.json"); continue
        base = s.get("baseline", {})
        rows.append(
            f"{m} & baseline & "
            f"{base.get('mean_score_direct',0):.3f} & {base.get('mean_score_indirect',0):.3f} & 0.000 \\\\"
        )
        for pname, p in s.get("perturbations", {}).items():
            rows.append(
                f"{m} & {pname.replace('_',' ')} & "
                f"{p['mean_score_direct']:.3f} & {p['mean_score_indirect']:.3f} & "
                f"{p['delta_recall']:+.3f} \\\\"
            )
    return "\n".join(rows)


def table_interpret():
    rows = []
    for m in ["llama-2-7b", "llama-3.1-8b"]:
        s = _load(f"{m}_seed42_interpret")
        if s is None:
            rows.append(f"% MISSING {m}_seed42_interpret.json"); continue
        wd_pos = ", ".join([str(t) for t, _ in s.get("top_direct_pos", [])[:12]])
        wd_neg = ", ".join([str(t) for t, _ in s.get("top_direct_neg", [])[:12]])
        wi_pos = ", ".join([str(t) for t, _ in s.get("top_indirect_pos", [])[:12]])
        wi_neg = ", ".join([str(t) for t, _ in s.get("top_indirect_neg", [])[:12]])
        rows.append(f"{m} / direct   & {wd_pos} & {wd_neg} \\\\")
        rows.append(f"{m} / indirect & {wi_pos} & {wi_neg} \\\\")
    return "\n".join(rows)


def main():
    out_lines = [
        "% Auto-generated by src/compile_tables.py. Do not edit by hand.",
        "",
        "% Table 1 (multimodel) rows",
        table_multimodel(), "",
        "% Table 6 (layer sweep) rows",
        table_layer_sweep(), "",
        "% Table 8 (BIPIA) rows",
        table_bipia(), "",
        "% Table 10 (LOSO) rows",
        table_loso(), "",
        "% Table 11 (adaptive) rows",
        table_adaptive(), "",
        "% Table 12 (interpret) rows",
        table_interpret(), "",
        "% Table 13 (position) rows",
        table_position(), "",
    ]
    out_path = RESULTS_DIR / "paper_tables.tex"
    out_path.write_text("\n".join(out_lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
