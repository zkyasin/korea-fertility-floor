"""Shared by every script: paths, UN data readers, observed Korean fertility, chart style.

Each figure script saves the report version of its chart in figures/. With --slides it saves the
slide version in figures/slides/ instead: smaller, without title or source line.
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import rdata

ROOT = Path(__file__).resolve().parents[1]
DATA, FIGURES, RESULTS = ROOT / "data", ROOT / "figures", ROOT / "results"
SLIDES = "--slides" in sys.argv

KOREA = 410  # UN country code of the Republic of Korea

# Total fertility rate (children per woman), Statistics Korea, birth statistics.
KOSTAT_TFR = {
    2005: 1.085, 2006: 1.132, 2007: 1.259, 2008: 1.192, 2009: 1.149,
    2010: 1.226, 2011: 1.244, 2012: 1.297, 2013: 1.187, 2014: 1.205,
    2015: 1.239, 2016: 1.172, 2017: 1.052, 2018: 0.977, 2019: 0.918,
    2020: 0.837, 2021: 0.808, 2022: 0.778, 2023: 0.721, 2024: 0.748,
    2025: 0.800,
}

# UN editions published by five-year periods (WPP2022 and WPP2024 are annual).
PERIOD_EDITIONS = ["wpp2010", "wpp2012", "wpp2015", "wpp2017", "wpp2019"]
# Editions that forecast 2020-25, with the last period each had estimated.
JUMP_OFF = {"wpp2012": "2005-2010", "wpp2015": "2010-2015", "wpp2017": "2010-2015", "wpp2019": "2015-2020"}


def period_mean(tfr_by_year, start):
    """Mean over the UN period start to start + 5, which runs from mid-year to mid-year."""
    weights = [0.5, 1, 1, 1, 1, 0.5]
    return sum(w * tfr_by_year[start + i] for i, w in enumerate(weights)) / 5


def read_period_table(edition, table):
    """Fertility table of a five-year edition, indexed by UN country code.

    table: "tfr" (estimates), "tfrprojMed", "tfrproj80l", "tfrproj80u", "tfrproj95l" or "tfrproj95u".
    """
    df = pd.read_csv(DATA / edition / f"{table}.txt", sep="\t", comment="#", encoding="latin-1")
    return df.rename(columns={"country": "name"}).set_index("country_code")  # 2012 and 2015 say "country"


def period_columns(row):
    """Period columns of a row that hold a value, e.g. ["2010-2015", "2015-2020", ...]."""
    return [c for c in row.index if str(c)[:1].isdigit() and pd.notna(row[c])]


def read_annual_table(edition, table):
    """Table of the WPP2022 or WPP2024 R package, e.g. "tfr1dt" or "tfrproj5dt"."""
    parsed = rdata.parser.parse_file(DATA / edition / f"{table}.rda")
    with warnings.catch_warnings():  # R data.table objects are read as plain data frames
        warnings.simplefilter("ignore", UserWarning)
        return rdata.conversion.convert(parsed)[table]


def forecasts_2020_25(edition):
    """For each country: TFR at the edition's last estimate ("start"), the edition's 2020-25 forecast
    (median, 95% bounds) and what happened ("observed": the current UN estimate, WPP2024)."""
    current = read_annual_table("wpp2024", "tfrproj5dt")
    current = current[current.period == "2020-2025"]
    observed = dict(zip(current.country_code.astype(int), current.tfr.astype(float)))
    estimates = read_period_table(edition, "tfr")
    median, lo95, hi95 = (read_period_table(edition, t) for t in ("tfrprojMed", "tfrproj95l", "tfrproj95u"))
    rows = []
    for code in estimates.index:
        if code >= 900 or code not in observed or code not in lo95.index:  # codes 900+ are regions
            continue
        rows.append({"code": int(code), "name": estimates.loc[code, "name"],
                     "start": float(estimates.loc[code, JUMP_OFF[edition]]), "observed": observed[code],
                     "median": float(median.loc[code, "2020-2025"]),
                     "lo95": float(lo95.loc[code, "2020-2025"]), "hi95": float(hi95.loc[code, "2020-2025"])})
    return rows


# Okabe-Ito colours, distinct for colour-blind readers.
INK, INK_SOFT, GRID = "#1A1A1A", "#5C5C5C", "#E3E3E3"
BLUE, BLUE_LIGHT, ORANGE, VERMILION = "#0072B2", "#9DC6E3", "#E69F00", "#D55E00"
# Same meaning on every chart: black = observed, blue = UN, orange = our model, grey = no rebound.
OBSERVED, UN, OURS, OURS_LIGHT, NEUTRAL = INK, BLUE, VERMILION, ORANGE, "#8C8C8C"


def fig_size(report, slides):
    """Figure size in inches: report version, slide version."""
    return slides if SLIDES else report


def use_chart_style():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 14,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 14, "axes.labelcolor": INK, "axes.edgecolor": INK_SOFT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1,
        "axes.axisbelow": True,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK,
        "legend.frameon": False, "savefig.dpi": 200,
    })


def header(ax, text):
    """Title above the plot, report version only (on a slide, the slide title says it)."""
    if not SLIDES:
        ax.text(0, 1.03, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=15, color=INK)


def footnote(fig, ax, text):
    """Sources and notes under the chart, report version only."""
    if not SLIDES:
        fig.text(ax.get_position().x0, 0.0, text, ha="left", va="top", fontsize=10.5, color=INK_SOFT)


def save(fig, name):
    folder = FIGURES / "slides" if SLIDES else FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    print("Figure:", path.relative_to(ROOT))
