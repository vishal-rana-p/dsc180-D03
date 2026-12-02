"""List hard-coded paths in code (not in notebook outputs). Run from the repo root."""
import json, re
from pathlib import Path

PAT = re.compile(r"/home/|/Users/|~/|\.\./|week[0-9]/|vishal_rana|xiang_week3|/private/")
SKIP = {"README.md", "find_hardcoded_paths.py", "add_paths_cell.py"}
files = [p for ext in ("py", "ipynb", "yaml", "json", "md") for p in Path(".").rglob(f"*.{ext}")
         if ".git" not in p.parts and ".ipynb_checkpoints" not in p.parts and p.name not in SKIP]

for f in sorted(files):
    if f.suffix == ".ipynb":
        cells = json.loads(f.read_text()).get("cells", [])
        lines = [(f"cell {i}", l) for i, c in enumerate(cells) for l in "".join(c["source"]).splitlines()]
    else:
        lines = [(f"line {i+1}", l) for i, l in enumerate(f.read_text(errors="ignore").splitlines())]
    hits = [(where, l.strip()[:150]) for where, l in lines if PAT.search(l)]
    if hits:
        print(f"\n{f}")
        for where, l in hits:
            print(f"   {where:>9}: {l}")
