"""Figure style shared by the figure programs: fonts, colours, panel letters, legend row and export."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402

INK = "#1A1A1A"  # axes, text, main data
KEY = "#2C5FAA"  # the one accent
ERROR = "#C0392B"  # errors and the worse outcome only
CONTEXT = "#9AA0A6"  # secondary data
ACCENT3 = "#C65102"  # a further accent
MUTED = "#6B7280"  # notes and reference lines


def _ensure_arial():
    """Register the system Arial TTFs so matplotlib resolves 'Arial' (not a DejaVu
    fallback). Returns True if Arial is available after registration."""
    import os
    for p in ('/System/Library/Fonts/Supplemental/Arial.ttf',
              '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
              '/System/Library/Fonts/Supplemental/Arial Italic.ttf',
              '/Library/Fonts/Arial.ttf'):
        if os.path.exists(p):
            try:
                _fm.fontManager.addfont(p)
            except Exception:
                pass
    return 'Arial' in {f.name for f in _fm.fontManager.ttflist}


def apply_style():
    has_arial = _ensure_arial()
    family = ['Arial', 'Helvetica', 'Helvetica Neue', 'DejaVu Sans']
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': family,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
        'font.size': 8,
        'axes.titlesize': 8, 'axes.titleweight': 'bold',
        'axes.labelsize': 8, 'axes.labelweight': 'bold',
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': True, 'axes.spines.bottom': True,
        'axes.edgecolor': INK, 'axes.linewidth': 0.8,
        'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 300, 'figure.dpi': 120,
    })
    if not has_arial:
        import warnings
        warnings.warn('Arial not found; falling back to Helvetica/DejaVu Sans.')
    return has_arial


def save(fig, path_no_ext, dpi=600):
    """Saves the figure as PDF (vector) and PNG (600 dpi)."""
    from pathlib import Path
    p = Path(path_no_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f"{p}.{ext}", dpi=dpi, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    return f"{p}.png"


def panel(ax, letter, dx=-0.16, dy=1.06, fontsize=14):
    """Bold lowercase panel letter at the top left."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=fontsize,
            fontweight='bold', va='top', ha='left', color=INK)


def legend_below(fig, handles, labels, ncol=5, y=-0.02, fontsize=8):
    leg = fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, y),
                     ncol=ncol, fontsize=fontsize, frameon=False, handletextpad=0.6,
                     columnspacing=1.8)
    for txt in leg.get_texts():
        txt.set_fontweight('bold')
    return leg


def swatch(color, marker='o', ls='-', lw=2.6):
    """A bold colored line+marker handle for a horizontal legend row."""
    return mlines.Line2D([], [], color=color, lw=lw, marker=marker, ms=7,
                         mfc=color, mec='white', mew=0.6, ls=ls)
