"""Slide 2: every UN edition since 2010 projected a rebound of Korean fertility.

Median TFR projected for Korea by each edition of the UN World Population Prospects, from the
edition's last estimate, against the observed rate. All editions are drawn by five-year period
(WPP2022 and WPP2024 also publish annual medians, which wobble with simulation noise). Curves are
lightly smoothed for display: first and last values stay exact, no other moves by more than 0.01.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import make_smoothing_spline

from common import (INK, KOREA, KOSTAT_TFR, PERIOD_EDITIONS, SLIDES, fig_size, footnote, header,
                    period_columns, read_annual_table, read_period_table, save, use_chart_style)

LEADER = "#9A9A9A"  # thin grey lines that tie a label to its point
SMOOTHING = 20  # spline penalty: light, no UN value moves by more than 0.01

# Each edition's path as (x, TFR) points: its last estimate, then its five-year median
# projections. A period such as "2025-2030" is drawn at its middle (2027.5).
paths = {}
for edition in PERIOD_EDITIONS:
    estimates = read_period_table(edition, "tfr").loc[KOREA]
    median = read_period_table(edition, "tfrprojMed").loc[KOREA]
    last = period_columns(estimates)[-1]
    points = [(int(last[:4]) + 2.5, float(estimates[last]))]
    points += [(int(p[:4]) + 2.5, float(median[p])) for p in period_columns(median)]
    paths[edition] = points
for edition in ["wpp2022", "wpp2024"]:
    estimates = read_annual_table(edition, "tfr1dt")
    last = estimates[estimates.country_code == KOREA].sort_values("year").iloc[-1]
    median = read_annual_table(edition, "tfrproj5dt")
    median = median[median.country_code == KOREA]
    # The last estimate is a single year (2021, 2023); 2020-2025 mixes estimates and projections,
    # so the path goes from that estimate straight to 2025-2030.
    points = [(float(last.year), float(last.tfr))]
    for period, tfr in sorted(zip(median.period, median.tfr)):
        if int(period[:4]) > last.year:
            points.append((int(period[:4]) + 2.5, float(tfr)))
    paths[edition] = points

print("South Korea, median TFR by UN edition: starting point -> 2095-2100")
for edition, points in paths.items():
    print(f"  {edition.upper()}: {points[0][1]:.2f} ({points[0][0]:g}) -> {points[-1][1]:.2f}")


def spread(values, gap):
    """Label heights as close as possible to the values, at least `gap` apart."""
    order = sorted(values, key=values.get, reverse=True)
    heights = dict(values)
    for _ in range(1000):
        moved = False
        for upper, lower in zip(order, order[1:]):
            overlap = gap - (heights[upper] - heights[lower])
            if overlap > 1e-6:
                heights[upper] += overlap / 2
                heights[lower] -= overlap / 2
                moved = True
        if not moved:
            break
    return heights


use_chart_style()
fig, ax = plt.subplots(figsize=fig_size((11, 5.8), slides=(11, 3.55)))
shades = plt.get_cmap("Blues")(np.linspace(0.45, 1.0, len(paths)))

ends, largest_shift = {}, 0.0
for (edition, points), shade in zip(paths.items(), shades):
    x, y = map(np.array, zip(*points))
    weights = np.ones_like(y)
    weights[[0, -1]] = 1e4  # keep the starting estimate and the 2095-2100 value exact
    curve = make_smoothing_spline(x, y, w=weights, lam=SMOOTHING)
    largest_shift = max(largest_shift, float(np.abs(curve(x) - y).max()))
    smooth_x = np.linspace(x[0], x[-1], 500)
    ax.plot(smooth_x, curve(smooth_x), color=shade, lw=2.2, solid_capstyle="round")
    ends[edition] = (x[-1], y[-1])
print(f"Smoothing for display: largest shift from a UN value = {largest_shift:.3f}")

# Labels at the right end, moved apart where values are close (2015 and 2017), with a thin
# grey leader so the move is not read as part of the curve.
label_y = spread({edition: end[1] for edition, end in ends.items()}, gap=0.11 if SLIDES else 0.085)
for edition, (x_end, y_end) in ends.items():
    ax.plot([x_end + 1, 2102], [y_end, label_y[edition]], color=LEADER, lw=0.8, clip_on=False)
    ax.text(2103, label_y[edition], f"{edition[3:]} edition: {y_end:.2f}", va="center",
            fontsize=12.5, color=INK, clip_on=False)

years = sorted(KOSTAT_TFR)
ax.plot(years, [KOSTAT_TFR[y] for y in years], color=INK, lw=3.2, solid_capstyle="round",
        solid_joinstyle="round")
ax.plot([2023, 2025], [KOSTAT_TFR[2023], KOSTAT_TFR[2025]], "o", color=INK, ms=7)
leader = dict(arrowstyle="-", color=LEADER, lw=0.8, shrinkA=3, shrinkB=5)
ax.annotate("0.72 in 2023", (2023, KOSTAT_TFR[2023]), xytext=(2015, 0.62), fontsize=12.5,
            arrowprops=leader)
ax.annotate("0.80 in 2025", (2025, KOSTAT_TFR[2025]), xytext=(2031, 0.66), fontsize=12.5,
            arrowprops=leader)

ax.set_xlim(2004, 2101)
ax.set_ylim(0.55, 2.15)
ax.set_xticks(range(2010, 2101, 10))
ax.set_ylabel("Children per woman")
ax.legend(handles=[Line2D([], [], color=INK, lw=3.2, label="Observed (Statistics Korea)"),
                   Line2D([], [], color=shades[len(shades) // 2], lw=2.2,
                          label="UN median projection, one line per edition")],
          loc="upper left", fontsize=12.5)
header(ax, "South Korea: total fertility rate projected by each edition of the UN World Population Prospects")
footnote(fig, ax, "Sources: UN World Population Prospects 2010-2024 (official wpp data packages); Statistics Korea. "
                  "UN medians by five-year period, drawn at mid-period, lightly smoothed "
                  "(no value moves by more than 0.01).")
save(fig, "vintage_paths")
