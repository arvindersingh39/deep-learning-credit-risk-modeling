"""Project paths and one ggplot2-style theme shared by every notebook."""

import logging
from pathlib import Path

import matplotlib as mpl
from plotnine import element_blank, element_line, element_rect, element_text, theme, theme_bw

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

# Parameter order used everywhere, with display labels (matplotlib mathtext).
PARAMS = ["L", "sigma_a", "lam", "mu_J", "sigma_J"]
LABELS = {
    "L": r"$L$",
    "sigma_a": r"$\sigma_a$",
    "lam": r"$\lambda$",
    "mu_J": r"$\mu_J$",
    "sigma_J": r"$\sigma_J$",
}
# Labels of the transformed coordinates g(theta) used as network inputs.
G_LABELS = {
    "L": r"$\mathrm{logit}(L/L_{\max})$",
    "sigma_a": r"$\ln\sigma_a$",
    "lam": r"$\ln\lambda$",
    "mu_J": r"$\ln(-\mu_J)$",
    "sigma_J": r"$\ln\sigma_J$",
}

# Okabe-Ito colours (colour-blind safe), one fixed colour per sampling scheme.
SCHEME_COLOURS = {
    "Sampling 1": "#999999",   # uniform
    "Sampling 2": "#E69F00",   # realistic
}
UB_COLOUR = "#56B4E9"          # uniform reference law U_B (test set)
ACCENT = "#D55E00"

# fontTools logs a harmless note about the STIX kerning table on every PDF save.
logging.getLogger("fontTools").setLevel(logging.ERROR)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)


def theme_crm(base_size: float = 9, width: float = 6.5, height: float = 3.6):
    """theme_bw with a light grid, open strips and no legend title."""
    return theme_bw(base_size=base_size, base_family="serif") + theme(
        figure_size=(width, height),
        panel_grid_minor=element_blank(),
        panel_grid_major=element_line(color="#E5E5E5", size=0.4),
        panel_border=element_rect(color="black", size=0.6),
        strip_background=element_rect(fill="white", color="black", size=0.6),
        strip_text=element_text(size=base_size),
        legend_title=element_blank(),
        legend_key=element_blank(),
        axis_ticks=element_line(color="black", size=0.4),
    )


def save(plot, name: str, notebook: str):
    """Write the plot as PDF and PNG under figures/<notebook>/ and return it for display."""
    out = FIGURES / notebook
    out.mkdir(parents=True, exist_ok=True)
    plot.save(out / f"{name}.pdf", verbose=False)
    plot.save(out / f"{name}.png", dpi=200, verbose=False)
    return plot
