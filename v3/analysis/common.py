"""Paths shared by the v3 analysis scripts. Results of the first submission (v2/results) and of the revision
(v3/results) are combined into one folder of links, so that every script reads a single results tree."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = Path(os.environ.get("FRUIT_OUT", HERE / "out")); OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / "combined_results"
sys.path.insert(0, str(REPO / "v3" / "src"))
def combine():
    for src in (REPO / "v2" / "results", REPO / "v3" / "results"):
        for p in src.rglob("*"):
            if p.is_file():
                q = RES / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True)
                if q.exists() or q.is_symlink(): q.unlink()
                q.symlink_to(p)
    return RES
R = str(RES) + "/"; AN = str(OUT) + "/"; FIG = str(OUT / "figures") + "/"; SUPP = str(OUT / "supp") + "/"
os.makedirs(FIG, exist_ok=True); os.makedirs(SUPP, exist_ok=True)
