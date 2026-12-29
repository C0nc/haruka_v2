"""Panel letters of the AD plaque figure (Fig. 2 and its Extended Data page).

The layout itself lives in figures_paper/paper_panels.py (single source of truth for every figure); this module
keeps the LET() lookup used by the fig3/ panel scripts.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paper_panels import FIGS, letters as LET  # noqa: E402,F401

MAIN = [[stem for stem, _, _ in row] for row in FIGS['Fig2_AD_plaque']['rows']]
ED3 = [[stem for stem, _, _ in row] for row in FIGS['Fig2_ED_AD_plaque']['rows']]
PAGES = {'Fig2': MAIN, 'Fig2_ED': ED3}
