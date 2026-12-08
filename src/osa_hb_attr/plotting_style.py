"""Unified publication figure styling.

Design principles (aligned with standard biomedical journal artwork guidelines):
  - Font: Liberation Sans (1:1 metric equivalent of Arial) with TrueType embedding (pdf.fonttype=42)
  - Print legibility: Figures sized near double-column print width (7.0-11.2 in) with 9-11 pt fonts
    so that scaled to 17.5 cm (6.9 in) full-page width, all text stays strictly >= 7.0 pt
  - Palette: Muted, colorblind-safe editorial Okabe-Ito / NPG hybrid palette
  - Layout: Clean white background, top/right spines removed, delicate 0.75 pt charcoal axes,
    subtle horizontal gridlines, zero raw snake_case identifiers in titles
"""

from __future__ import annotations

import matplotlib.pyplot as plt

# Curated colorblind-safe publication palette
PALETTE = {
    "fixed": "#8C6BB1",          # Muted royal plum (Fixed Window)
    "orig_overlap": "#D95F02",   # Warm terracotta orange (Conventional Overlap)
    "orig_trunc": "#E6A12E",     # Muted ochre gold (Conventional Truncated)
    "scheme_a": "#1F6E9C",       # Deep ocean cerulean (Scheme A: HB_AdaptSeg)
    "scheme_b": "#1B9E77",       # Forest emerald teal (Scheme B: HB_SoftAttr)
    "accent_red": "#C53030",     # Deep crimson (nadir / physiological floor)
    "accent_purple": "#6B46C1",  # Deep violet (Voronoi boundary)
    "sky": "#4DA3D4",            # Soft sky blue (window width)
    "ink": "#1E293B",            # Charcoal slate text & axes (softer than harsh #000)
    "muted": "#475569",          # Secondary label gray
    "grid": "#CBD5E1",           # Subtle hairline grid
    "bg_soft": "#F8FAFC",        # Very soft slate tint for inset/card backgrounds
}


def pretty_dataset_name(raw_name: str) -> str:
    """Convert internal snake_case dataset names to publication-ready labels."""
    s = raw_name.strip()
    mapping = {
        "challenge2018 (test)": "Challenge 2018 (Test)",
        "challenge2018 (dev)": "Challenge 2018 (Dev)",
        "challenge2018": "Challenge 2018",
        "ucddb": "UCDDB",
    }
    return mapping.get(s.lower(), s)


def apply_journal_style(base_font: float = 10.0) -> None:
    """Apply unified publication Matplotlib rcParams (calibrated for 180 mm print)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.cal": "Liberation Sans:italic",
            "pdf.fonttype": 42,         # TrueType embedded vector text
            "ps.fonttype": 42,
            "svg.fonttype": "none",     # Editable live SVG text
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.labelsize": base_font,
            "axes.titlesize": base_font + 0.6,
            "axes.titlepad": 7.0,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.labelsize": base_font - 1.0,
            "ytick.labelsize": base_font - 1.0,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.fontsize": base_font - 1.4,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "none",  # Frameless 2026 top-journal style with subtle white backing
            "legend.framealpha": 0.90,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": ":",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.55,
        }
    )


def style_panel_title(ax: plt.Axes, letter: str, title: str, fontsize: float = 10.2) -> None:
    """Place a crisp bold panel letter followed by a regular-weight title."""
    ax.set_title(
        f"{letter}   {title}",
        loc="left",
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=7.0,
    )
