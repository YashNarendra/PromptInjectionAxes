#!/usr/bin/env python3
"""Idempotent patcher for config.py + models.py to support POOL env override
and last1/last8/mean pool modes."""
import pathlib, re, sys

ROOT = pathlib.Path("/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src")

# --- config.py ---
cfg = ROOT / "config.py"
s = cfg.read_text()
if 'os.environ.get("POOL"' not in s:
    if "import os" not in s.splitlines()[0:5]:
        s = "import os\n" + s
    s = s.replace(
        'POOL                    = "last4"',
        'POOL                    = os.environ.get("POOL", "last4")',
    )
    cfg.write_text(s)
    print("config.py patched")
else:
    print("config.py already patched")

# --- models.py ---
mdl = ROOT / "models.py"
s = mdl.read_text()
if 'self.pool == "last8"' in s:
    print("models.py already patched")
    sys.exit(0)

old = '''        elif self.pool == "last":
            p = h[torch.arange(h.shape[0]), last_idx]
        else:
            raise ValueError(f"unknown pool: {self.pool}")'''

new = '''        elif self.pool in ("last", "last1"):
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
            raise ValueError(f"unknown pool: {self.pool}")'''

assert old in s, "models.py anchor not found"
s = s.replace(old, new)
mdl.write_text(s)
print("models.py patched")
