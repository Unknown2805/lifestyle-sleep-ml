"""Pengaturan bersama untuk skrip analisis (EDA & grafik hasil)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND))

# Warna konsisten di semua grafik
C_BASE = "#94a3b8"   # baseline (abu kebiruan)
C_TUNED = "#0ea5e9"  # tuned (biru)
C_ACCENT = "#f59e0b"
C_DARK = "#0f172a"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "font.size": 9.5,
    }
)


def save(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print("  ->", path.relative_to(ROOT))
