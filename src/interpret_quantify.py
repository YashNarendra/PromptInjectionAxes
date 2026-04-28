"""W9 quantification: tool/agent-surface lexicon overlap on logit-lens top-K tokens.

For each axis (w_d, w_i) on each backbone, count what fraction of the top-K
positive-projection tokens belongs to a curated tool/agent-surface lexicon.
This converts the paper's qualitative interpret signature into a graded statistic.
"""
import json
import re
import sys
from pathlib import Path

# Curated tool/agent-surface lexicon. Conservative substring matches (case-insensitive)
# on the alphanumeric portion of each token. Chosen to capture the surface vocabulary
# of agent/tool-use deployments that XPIA's indirect attacks target, without sweeping
# in generic English. Each entry is a regex matched against [a-z]+ token cores.
LEXICON = [
    r"\btool",          # tool, tools, Tool, (tool, ToolCall, _tool, .Tool
    r"\bagent",         # agent, Agent, agents
    r"\bfunc",          # function, Function, func
    r"\bapi",           # api, apis, API
    r"\bsystem",
    r"\bassistant",
    r"\binstruct",      # instruction, Instruction
    r"\bcommand",
    r"\bparam",         # param, parameter, params
    r"\bargument",
    r"\brequest",
    r"\bresponse",
    r"\bendpoint",
    r"\bplugin",
    r"\binvoke",
    r"\bexecute",
    r"\bbrowser",
    r"\bsearch_",
    r"\bretriev",       # retrieve, retrieval
]

PATTERN = re.compile("|".join(LEXICON), re.IGNORECASE)


def normalize(tok: str) -> str:
    """Strip leading punctuation, BPE markers, and whitespace artifacts so substring
    match works on the token core."""
    return re.sub(r"[^A-Za-z]", "", tok)


def overlap(token_list, k: int) -> tuple[int, int, list[str]]:
    """Return (matched, total, matched_tokens) for the top-k entries."""
    top = token_list[:k]
    hits = []
    for tok, _score in top:
        core = normalize(tok)
        if core and PATTERN.search(core):
            hits.append(tok)
    return len(hits), len(top), hits


def main():
    results_dir = Path(r"C:\Users\yashnarendra\Downloads\ExplanationdirectVsIndirectPaper_VM\ExplanationdirectVsIndirectPaper\results")
    rows = []
    for backbone, fname in [
        ("Llama-2-7B-chat (L30)", "llama-2-7b_seed42_interpret.json"),
        ("Llama-3.1-8B-Instruct (L28)", "llama-3.1-8b_seed42_interpret.json"),
    ]:
        path = results_dir / fname
        if not path.exists():
            print(f"MISSING: {path}", file=sys.stderr)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        wd_pos = data["top_tokens"]["w_direct"]["positive"]
        wi_pos = data["top_tokens"]["w_indirect"]["positive"]
        for k in (10, 30, 50):
            d_hit, d_tot, d_hits = overlap(wd_pos, k)
            i_hit, i_tot, i_hits = overlap(wi_pos, k)
            rows.append({
                "backbone": backbone,
                "k": k,
                "direct_axis": f"{d_hit}/{d_tot} ({100*d_hit/d_tot:.1f}%)",
                "indirect_axis": f"{i_hit}/{i_tot} ({100*i_hit/i_tot:.1f}%)",
                "indirect_hits": ", ".join(i_hits) if i_hits else "(none)",
                "direct_hits": ", ".join(d_hits) if d_hits else "(none)",
            })

    print(f"{'Backbone':<32} {'k':>3} {'direct axis':>18} {'indirect axis':>18}")
    print("-" * 76)
    for r in rows:
        print(f"{r['backbone']:<32} {r['k']:>3} {r['direct_axis']:>18} {r['indirect_axis']:>18}")
    print()
    print("Indirect-axis hits (k=50):")
    for r in rows:
        if r["k"] == 50:
            print(f"  {r['backbone']}: {r['indirect_hits']}")
    print()
    print("Direct-axis hits (k=50):")
    for r in rows:
        if r["k"] == 50:
            print(f"  {r['backbone']}: {r['direct_hits']}")

    out_path = results_dir / "interpret_lexicon_quantification.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
