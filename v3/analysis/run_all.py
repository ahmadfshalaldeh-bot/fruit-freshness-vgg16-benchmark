"""Regenerate every new number, table and figure of the revised article (round 1) from the released records.
Usage: python run_all.py   (outputs go to v3/analysis/out, or to $FRUIT_OUT). No GPU and no images are needed."""
import subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import combine; combine()
here = os.path.dirname(os.path.abspath(__file__))
for s in ['agg.py', 'e3stats.py', 'controls.py', 'strict.py', 'strict_stats.py', 'pairs.py', 'probes.py', 'residual.py', 'figures_rev.py', 'figure5.py', 'supplement.py']:
    print(f'\n===== {s}', flush=True)
    subprocess.run([sys.executable, os.path.join(here, s)], check=True)
