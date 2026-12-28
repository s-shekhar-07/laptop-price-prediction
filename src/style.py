import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, MUTED, GRID = "#b9bec6", "#191919", "#666666", "#e8e8e8"
SEGMENT_COLORS = {"Everyday": BLUE, "Performance": ORANGE, "Thin and light": AQUA}


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
        "legend.frameon": False,
    })


thousands = FuncFormatter(lambda v, _: f"₹{v / 1000:,.0f}k")
