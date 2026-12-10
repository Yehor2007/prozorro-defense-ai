"""One look for every chart: palette, number formats, label truncation, PNG output.

Colors follow the project's validated categorical palette (blue, orange, aqua ...,
assigned in fixed order; adjacent pairs clear the colorblind separation targets).
Single-series charts use blue only; a second series is orange. Marks are thin,
grid is a recessive hairline, values are labelled at the bar tip, text is never
tinted with the series color.
"""

import io
import re

import matplotlib

matplotlib.use("Agg")  # no display on the server

import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
MUTED = "#c4c4c4"  # "everything else" bars when one entity is the story

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = SERIES[0], SERIES[1]

WIDTH_IN, HEIGHT_IN, DPI = 8.0, 5.0, 150
MAX_LABEL_CHARS = 40


# Official legal forms are 30+ characters of every name and carry no information on a chart.
LEGAL_FORMS = [
    (r"товариство з обмеженою відповідальністю", "ТОВ"),
    (r"приватне акціонерне товариство", "ПрАТ"),
    (r"публічне акціонерне товариство", "ПАТ"),
    (r"акціонерне товариство", "АТ"),
    (r"державне некомерційне підприємство", "ДНП"),
    (r"комунальне некомерційне підприємство", "КНП"),
    (r"комунальне підприємство", "КП"),
    (r"державне підприємство", "ДП"),
    (r"приватне підприємство", "ПП"),
    (r"військова частина", "в/ч"),
]


def shorten_legal_form(text: str) -> str:
    for pattern, abbr in LEGAL_FORMS:
        text = re.sub(pattern, abbr, text, flags=re.IGNORECASE)
    return text


def truncate(text, limit: int = MAX_LABEL_CHARS) -> str:
    text = re.sub(r"\s+", " ", shorten_legal_form(str(text))).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def fmt_uah(value: float, with_unit: bool = True) -> str:
    """46_700_000 -> '46.7 млн грн'; keeps three significant digits at every scale."""
    v = float(value)
    sign = "-" if v < 0 else ""
    a = abs(v)
    for scale, unit in ((1e9, "млрд"), (1e6, "млн"), (1e3, "тис.")):
        if a >= scale:
            n = a / scale
            text = f"{n:.0f}" if n >= 100 else f"{n:.1f}".rstrip("0").rstrip(".")
            return f"{sign}{text} {unit}" + (" грн" if with_unit else "")
    return f"{sign}{a:,.0f}".replace(",", " ") + (" грн" if with_unit else "")


def fmt_count(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def fmt_pct(value: float) -> str:
    return f"{value:.0f}%"


def new_figure(title: str, subtitle: str | None = None, panels: int = 1, stacked: bool = False):
    """`stacked` puts the panels in rows (tall image) instead of side by side — use it
    when category names are long, since side-by-side panels each get half the width."""
    shape, size = ((panels, 1), (WIDTH_IN, HEIGHT_IN * 0.62 * panels + 0.9)) if stacked else ((1, panels), (WIDTH_IN, HEIGHT_IN))
    fig, axes = plt.subplots(*shape, figsize=size, facecolor=SURFACE)
    axes = [axes] if panels == 1 else list(axes)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    fig.text(0.02, 0.965, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    if subtitle:
        fig.text(0.02, 0.905, subtitle, fontsize=9, color=INK_SECONDARY, ha="left", va="top")
    return fig, axes


def to_png(fig, footer: str | None = "Джерело: Prozorro · Prozorro Defense AI") -> bytes:
    if footer:
        fig.text(0.98, 0.012, footer, fontsize=7, color=INK_SECONDARY, ha="right", va="bottom")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return buf.getvalue()


def empty_chart(title: str, message: str = "Немає даних для обраних параметрів") -> bytes:
    fig, (ax,) = new_figure(title)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color=INK_SECONDARY, transform=ax.transAxes)
    return to_png(fig)
