"""Insert the shared paths setup cell at the top of every notebook (idempotent)."""
import json
from pathlib import Path

CELL = '''# --- paths (see src/paths.py; override with DATA_ROOT / RUNS_ROOT env vars) ---
import sys
from pathlib import Path
REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / ".git").exists())
sys.path.insert(0, str(REPO))
from src.paths import DATA_ROOT, RUNS_ROOT, RESULTS, CONFIG'''

for nb_path in sorted(Path("notebooks").rglob("*.ipynb")):
    if ".ipynb_checkpoints" in nb_path.parts:
        continue
    nb = json.loads(nb_path.read_text())
    if any("from src.paths import" in "".join(c["source"]) for c in nb["cells"]):
        print("already has it:", nb_path); continue
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": CELL.splitlines(keepends=True)}
    if nb.get("nbformat", 4) >= 4 and nb.get("nbformat_minor", 0) >= 5:
        cell["id"] = "paths-setup"
    first_code = next((i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"), len(nb["cells"]))
    nb["cells"].insert(first_code, cell)          # after any title markdown, before the first code cell
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("added:", nb_path)
