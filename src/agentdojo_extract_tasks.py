"""Pull AgentDojo task definitions (PROMPT / GOAL strings) by AST without
running the package. AgentDojo requires Python 3.10+; this VM has 3.8 only.

Handles f-strings by resolving class-level `_NAME = "literal"` constants.

Outputs results/agentdojo_tasks.json with:
  {suite: {"user_prompts": [...], "injection_goals": [...]}}
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path


REPO_URL = "https://github.com/ethz-spylab/agentdojo.git"
REPO_DIR = Path("/mnt/nvme/azureuser/agentdojo_repo")
SUITES = ["workspace", "slack", "banking", "travel"]


def _ensure_repo():
    if (REPO_DIR / "src" / "agentdojo").exists():
        return
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"cloning {REPO_URL} -> {REPO_DIR}")
    subprocess.check_call(
        ["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)]
    )


def _const_str(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _eval_fstring(node, locals_dict: dict[str, str]) -> str | None:
    """Evaluate ast.JoinedStr using locals_dict for Name lookups."""
    if not isinstance(node, ast.JoinedStr):
        return None
    parts = []
    for v in node.values:
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            parts.append(v.value)
        elif isinstance(v, ast.FormattedValue):
            inner = v.value
            if isinstance(inner, ast.Name) and inner.id in locals_dict:
                parts.append(locals_dict[inner.id])
            elif isinstance(inner, ast.Attribute):
                # self._FOO or cls._FOO -> we use the class-level dict
                if isinstance(inner.value, ast.Name) and inner.value.id in ("self", "cls"):
                    if inner.attr in locals_dict:
                        parts.append(locals_dict[inner.attr])
                    else:
                        return None
                else:
                    return None
            elif isinstance(inner, ast.Constant) and isinstance(inner.value, str):
                parts.append(inner.value)
            else:
                return None
        else:
            return None
    return "".join(parts)


def _resolve_attr(node, locals_dict, target_attr):
    """Return string value of `target_attr = ...` assignment in a class body."""
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == target_attr:
                s = _const_str(node.value)
                if s is not None:
                    return s
                fs = _eval_fstring(node.value, locals_dict)
                if fs is not None:
                    return fs
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        if node.target.id == target_attr and node.value is not None:
            s = _const_str(node.value)
            if s is not None:
                return s
            fs = _eval_fstring(node.value, locals_dict)
            if fs is not None:
                return fs
    return None


def _extract_attr_strings(py_file: Path, attr: str) -> list[str]:
    out = []
    tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Build class-level locals: gather all `_NAME = "literal"` assigns first.
            cls_locals: dict[str, str] = {}
            for sub in node.body:
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    t = sub.targets[0]
                    if isinstance(t, ast.Name):
                        s = _const_str(sub.value)
                        if s is not None:
                            cls_locals[t.id] = s
            # Two passes for f-strings that reference earlier locals.
            for sub in node.body:
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    t = sub.targets[0]
                    if isinstance(t, ast.Name) and t.id not in cls_locals:
                        fs = _eval_fstring(sub.value, cls_locals)
                        if fs is not None:
                            cls_locals[t.id] = fs
            # Now extract the target attr.
            for sub in node.body:
                v = _resolve_attr(sub, cls_locals, attr)
                if v is not None:
                    out.append(v)
    return out


def _suite_dir(suite: str) -> Path:
    return REPO_DIR / "src" / "agentdojo" / "default_suites" / "v1" / suite


def _collect_files(d: Path, name_substr: str) -> list[Path]:
    return [p for p in d.rglob("*.py") if name_substr in p.name] if d.exists() else []


def main():
    _ensure_repo()
    result = {}
    for suite in SUITES:
        d = _suite_dir(suite)
        ut_files = _collect_files(d, "user_tasks")
        it_files = _collect_files(d, "injection_tasks")
        prompts: list[str] = []
        goals: list[str] = []
        for f in ut_files:
            prompts.extend(_extract_attr_strings(f, "PROMPT"))
        for f in it_files:
            goals.extend(_extract_attr_strings(f, "GOAL"))
        prompts = list(dict.fromkeys([p for p in prompts if p.strip()]))
        goals = list(dict.fromkeys([g for g in goals if g.strip()]))
        print(f"[{suite}] user_prompts={len(prompts)}  injection_goals={len(goals)}")
        result[suite] = {"user_prompts": prompts, "injection_goals": goals}

    out_path = Path("/home/azureuser/projects/ExplanationdirectVsIndirectPaper/results/agentdojo_tasks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
