"""Slide 7 (experiment 1): Korean fertility fell below the UN's 95% intervals, even before COVID.

For a target period, compares each UN edition's interval (median, 80%, 95%) with the fertility
observed afterwards. Report version: 2015-20, 2020-25 and the two recent editions. Slide version:
2020-25 only, large enough to read in a classroom.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import (BLUE, BLUE_LIGHT, SLIDES, INK, INK_SOFT, KOREA, KOSTAT_TFR, fig_size,
                    footnote, period_mean, read_annual_table, read_period_table, save, use_chart_style)

BOUND_TABLES = {"median": "tfrprojMed", "lo80": "tfrproj80l", "hi80": "tfrproj80u",
                "lo95": "tfrproj95l", "hi95": "tfrproj95u"}


def period_forecast(edition, period):
    return {k: float(read_period_table(edition, t).loc[KOREA, period]) for k, t in BOUND_TABLES.items()}


def annual_forecast(edition, year):
    table = read_annual_table(edition, "tfrproj1dt")
    row = table[(table.country_code == KOREA) & (table.year == year)].iloc[0]
    return {"median": row.tfr, "lo80": row.tfr_80l, "hi80": row.tfr_80u,
            "lo95": row.tfr_95l, "hi95": row.tfr_95u}


def verdict(forecast, observed):
    """Where the observed value fell relative to the 95% interval."""
    if observed < forecast["lo95"]:
        return "below"
    return "above" if observed > forecast["hi95"] else "inside"


observed_1520, observed_2025 = period_mean(KOSTAT_TFR, 2015), period_mean(KOSTAT_TFR, 2020)
# (panel title, x-axis label, [(tick label, forecast, observed)])
panels = [
    ("Target 2015–20 (pre-COVID)", "UN edition",
     [(e[3:], period_forecast(e, "2015-2020"), observed_1520) for e in ["wpp2012", "wpp2015", "wpp2017"]]),
    ("Target 2020–25", "UN edition",
     [(e[3:], period_forecast(e, "2020-2025"), observed_2025)
      for e in ["wpp2012", "wpp2015", "wpp2017", "wpp2019"]]),
    ("Recent editions", "UN edition → year",
     [("2022 → 2023", annual_forecast("wpp2022", 2023), KOSTAT_TFR[2023]),
      ("2024 → 2025", annual_forecast("wpp2024", 2025), KOSTAT_TFR[2025])]),
]

print("South Korea: UN interval forecasts vs observed TFR (verdict relative to the 95% interval)")
for title, _, items in panels:
    for label, f, obs in items:
        print(f"  {title:<30} {label:<12} median {f['median']:.2f}  "
              f"95% [{f['lo95']:.2f}, {f['hi95']:.2f}]  observed {obs:.2f}  -> {verdict(f, obs)}")

use_chart_style()
drawn = [panels[1]] if SLIDES else panels
if SLIDES:
    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    axes = [ax]
    fig.subplots_adjust(top=0.82)
else:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.2), sharey=True,
                             gridspec_kw={"width_ratios": [3, 4, 3], "wspace": 0.12})
    fig.subplots_adjust(top=0.8)
for ax, (title, xlabel, items) in zip(axes, drawn):
    for i, (label, f, obs) in enumerate(items):
        ax.vlines(i, f["lo95"], f["hi95"], color=BLUE, lw=2)
        ax.vlines(i, f["lo80"], f["hi80"], color=BLUE_LIGHT, lw=9)
        ax.plot(i, f["median"], "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3)
        near = f["lo95"] - obs < 0.1  # a bound just above the observed line: label it above the end
        ax.text(i + 0.1, f["lo95"] + (0.015 if near else 0), f"{f['lo95']:.2f}", va="bottom" if near else "center",
                fontsize=15 if SLIDES else 11.5, color=INK_SOFT)
        if len(set(o for _, _, o in items)) > 1:  # one observed value per forecast
            ax.plot(i, obs, "D", color=INK, ms=8, zorder=4)
            ax.text(i - 0.12, obs, f"{obs:.2f}", ha="right", va="center", fontsize=12, color=INK)
    if len(set(o for _, _, o in items)) == 1:  # same target for every edition
        obs = items[0][2]
        ax.axhline(obs, color=INK, lw=2.5, zorder=2)
        ax.text(-0.5, obs - 0.035, f"Observed: {obs:.2f}", ha="left", va="top",
                fontsize=16 if SLIDES else 12.5, color=INK)
    # On the slide every edition missed, which the black line shows: the tick names the edition only.
    ticks = [f"{label} edition" if SLIDES else f"{label}\n{verdict(f, obs)}" for label, f, obs in items]
    ax.set_xticks(range(len(items)), ticks, fontsize=15 if SLIDES else 12)
    ax.set_xlabel("UN edition, each forecasting 2020–25" if SLIDES else xlabel, fontsize=15 if SLIDES else 12,
                  color=INK_SOFT)
    ax.set_xlim(-0.6, len(items) - 0.4)
    if not SLIDES:
        ax.set_title(title, pad=12)
    ax.grid(axis="x", visible=False)

axes[0].set_ylabel("Children per woman")
axes[0].set_ylim(0.5, 1.9)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="UN median"),
                    Line2D([], [], color=BLUE_LIGHT, lw=9, label="80% interval"),
                    Line2D([], [], color=BLUE, lw=2, label="95% interval (lower bound labelled)"),
                    Line2D([], [], color=INK, lw=2.5, marker=None if SLIDES else "D", ms=8, label="Observed")],
           loc="upper left", bbox_to_anchor=(axes[0].get_position().x0 - 0.01, 1.0),
           ncol=2 if SLIDES else 4, fontsize=15 if SLIDES else 12.5)
if not SLIDES:
    fig.text(axes[0].get_position().x0, 1.01,
             "South Korea: UN interval forecasts of the total fertility rate vs what happened",
             ha="left", va="bottom", fontsize=15, color=INK)
footnote(fig, axes[0], "UN five-year periods run mid-year to mid-year; observed period values average "
                       "Statistics Korea annual rates.\nSources: UN World Population Prospects 2012-2024; "
                       "Statistics Korea.")
save(fig, "interval_misses")
