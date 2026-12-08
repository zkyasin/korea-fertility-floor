"""Slide 8 (experiment 1): not just Korea. Share of below-replacement countries whose 2020-25 fertility ended below
each UN edition's 95% interval; about 2.5% would if the intervals were well calibrated.

Also prints two numbers used on other slides:
- slide 9: real-time coverage for all countries below 2.1, the group of our hindcast;
- slide 10: which of the 39 countries that set the UN's long-run level ended below too.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (BLUE, BLUE_LIGHT, INK, INK_SOFT, JUMP_OFF, fig_size, footnote, forecasts_2020_25,
                    header, save, use_chart_style)

TARGET = "2020-2025"
GROUPS = [("below 1.5", 0.0, 1.5), ("1.5 to 2.1", 1.5, 2.1)]

# The 39 countries or areas in Phase III in WPP 2024, whose experience sets every country's
# long-run fertility level (UN, WPP 2024 Methodology, footnote 48), by UN country code.
PHASE3_WPP2024 = {
    36: "Australia", 40: "Austria", 52: "Barbados", 112: "Belarus", 56: "Belgium",
    70: "Bosnia and Herzegovina", 100: "Bulgaria", 156: "China", 344: "Hong Kong", 446: "Macao",
    192: "Cuba", 203: "Czechia", 208: "Denmark", 233: "Estonia", 246: "Finland", 250: "France",
    276: "Germany", 348: "Hungary", 380: "Italy", 392: "Japan", 832: "Jersey", 428: "Latvia",
    440: "Lithuania", 442: "Luxembourg", 499: "Montenegro", 528: "Netherlands", 578: "Norway",
    620: "Portugal", 498: "Republic of Moldova", 642: "Romania", 643: "Russian Federation",
    688: "Serbia", 703: "Slovakia", 705: "Slovenia", 724: "Spain", 752: "Sweden",
    756: "Switzerland", 804: "Ukraine", 840: "United States",
}
assert len(PHASE3_WPP2024) == 39

results, below_replacement, phase3_below = [], [], {}
for edition in JUMP_OFF:
    rows = forecasts_2020_25(edition)
    for r in rows:
        if r["code"] in PHASE3_WPP2024 and r["observed"] < r["lo95"]:
            phase3_below.setdefault(PHASE3_WPP2024[r["code"]], []).append(edition[3:])
    for name, low, high in GROUPS:
        group = [r for r in rows if low <= r["start"] < high]
        below = [r for r in group if r["observed"] < r["lo95"]]
        results.append({
            "edition": edition, "group": name, "n": len(group),
            "below": len(below) / len(group),
            "above": sum(r["observed"] > r["hi95"] for r in group) / len(group),
            "mean_error": np.mean([r["observed"] - r["median"] for r in group]),
            "below_names": [r["name"] for r in below],
        })
    group = [r for r in rows if r["start"] < 2.1]
    inside = sum(r["lo95"] <= r["observed"] <= r["hi95"] for r in group) / len(group)
    below_replacement.append((edition, len(group), inside))

print(f"Countries whose {TARGET} TFR ended outside the UN 95% interval (expected: 2.5% on each side)")
for r in results:
    print(f"  {r['edition'].upper()}  TFR {r['group']:<10} n={r['n']:<3} below={r['below']:.0%}  "
          f"above={r['above']:.0%}  mean error={r['mean_error']:+.2f}")
for r in results:
    if r["group"] == "below 1.5":
        print(f"  {r['edition'].upper()}, below the lower bound: {'; '.join(r['below_names'])}")
print("Real-time coverage of the 95% interval, all countries below 2.1 at the time (slide 9):")
for edition, n, inside in below_replacement:
    print(f"  {edition.upper()}: {inside:.0%} of {n} countries")
print("Phase III countries (WPP 2024) that ended below the 2020-25 interval (slide 10):")
for name, editions in sorted(phase3_below.items()):
    print(f"  {name}: editions {', '.join(editions)}")

use_chart_style()
fig, ax = plt.subplots(figsize=fig_size((11, 5.8), slides=(8.8, 4.3)))
x = np.arange(len(JUMP_OFF))
width = 0.36
for k, ((name, _, _), colour) in enumerate(zip(GROUPS, [BLUE, BLUE_LIGHT])):
    rows = [r for r in results if r["group"] == name]
    shares = [100 * r["below"] for r in rows]
    n_range = f"{min(r['n'] for r in rows)}–{max(r['n'] for r in rows)}"
    bars = ax.bar(x + (k - 0.5) * (width + 0.03), shares, width, color=colour,
                  label=f"TFR {name} at the time (n = {n_range})")
    for bar, share in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, share + 0.8, f"{share:.0f}%", ha="center",
                va="bottom", fontsize=13, color=INK)

ax.axhline(2.5, color=INK_SOFT, lw=1.5, ls=(0, (5, 4)),
           label="2.5%: expected if the intervals were well calibrated")
ax.set_xticks(x, [f"{e[3:]} edition" for e in JUMP_OFF])
ax.set_xlim(-0.6, len(x) - 0.4)
ax.set_ylim(0, 58)
ax.set_yticks(range(0, 51, 10))
ax.set_ylabel("Share of countries (%)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=12.5)
header(ax, f"Countries whose {TARGET} fertility ended below the lower bound of the UN's 95% interval")
footnote(fig, ax, "Observed 2020-25 values: current UN estimates (World Population Prospects 2024). Almost no "
                  "country ended above the upper bound (0-4%): the errors go one way.\n"
                  "Sources: UN World Population Prospects 2012-2024.")
save(fig, "coverage")
