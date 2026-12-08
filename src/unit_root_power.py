"""Slide 11 (experiment 3): a few decades of data cannot tell mean reversion from a random walk.

Monte Carlo: simulate x_t = rho * x_(t-1) + e_t (mean-reverting if rho < 1, random walk if rho = 1)
and count how often a Dickey-Fuller test (constant, 5% level) rejects the random walk. The rho that
matters is the one implied by the UN's own path for Korea, pulled from its 2023 level toward 1.62.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (INK, INK_SOFT, KOREA, fig_size, footnote, header, read_annual_table, save,
                    use_chart_style)

rng = np.random.default_rng(2026)
REPLICATIONS = 20_000
RHOS = np.round(np.arange(0.70, 1.0001, 0.01), 2)
LENGTHS = {35: INK, 100: "#A0A0A0"}  # years of data
LABEL_AT = {35: (0.80, 25), 100: (0.835, 87)}  # where each curve's name sits, clear of the curves
WORLD_MEAN = 1.62  # long-run level toward which the UN pulls Korea (WPP 2024 Methodology)


def simulate(rho, years, replications):
    shocks = rng.standard_normal((replications, years))
    x = np.empty((replications, years))
    x[:, 0] = shocks[:, 0] / np.sqrt(1 - rho**2) if rho < 1 else 0.0  # start in the long-run regime
    for t in range(1, years):
        x[:, t] = rho * x[:, t - 1] + shocks[:, t]
    return x


def dickey_fuller(x):
    """t-statistic of b in the regression  x_t - x_(t-1) = a + b * x_(t-1) + u_t."""
    dx, lag = np.diff(x, axis=1), x[:, :-1]
    lag_c = lag - lag.mean(axis=1, keepdims=True)
    sxx = (lag_c**2).sum(axis=1)
    b = (lag_c * dx).sum(axis=1) / sxx
    residuals = dx - dx.mean(axis=1, keepdims=True) - b[:, None] * lag_c
    s2 = (residuals**2).sum(axis=1) / (dx.shape[1] - 2)
    return b / np.sqrt(s2 / sxx)


# Pace of the pull implied by the UN's median path for Korea (WPP 2024).
estimates = read_annual_table("wpp2024", "tfr1dt")
projection = read_annual_table("wpp2024", "tfrproj1dt")
start = estimates[estimates.country_code == KOREA].sort_values("year").iloc[-1]
end = projection[(projection.country_code == KOREA) & (projection.year == 2100)].iloc[0]
RHO_UN = ((WORLD_MEAN - end.tfr) / (WORLD_MEAN - start.tfr)) ** (1 / (2100 - start.year))
print(f"UN path for Korea: {start.tfr:.2f} in {start.year:g} -> {end.tfr:.2f} in 2100, toward {WORLD_MEAN}: "
      f"implied rho = {RHO_UN:.3f} a year ({1 - RHO_UN:.1%} of the gap closed each year)")

power, power_un = {}, {}
for years in LENGTHS:
    critical = np.quantile(dickey_fuller(simulate(1.0, years, 200_000)), 0.05)
    power[years] = np.array([np.mean(dickey_fuller(simulate(r, years, REPLICATIONS)) < critical)
                             for r in RHOS])
    power_un[years] = np.mean(dickey_fuller(simulate(RHO_UN, years, 200_000)) < critical)
    print(f"{years} years: 5% critical value = {critical:.2f}")

print("Probability of detecting mean reversion (Dickey-Fuller, 5% level):")
for r in [0.80, 0.85, 0.90, 0.95, 0.97, 1.00]:
    i = int(np.argmin(np.abs(RHOS - r)))
    print(f"  rho = {r:.2f}:  " + "   ".join(f"{y} years {power[y][i]:.0%}" for y in LENGTHS))
print(f"  rho = {RHO_UN:.3f} (UN path):  " + "   ".join(f"{y} years {power_un[y]:.1%}" for y in LENGTHS))

use_chart_style()
fig, ax = plt.subplots(figsize=fig_size((11, 5.8), slides=(8.8, 4.3)))
for years, colour in LENGTHS.items():
    ax.plot(RHOS, 100 * power[years], color=colour, lw=2.5)
    ax.text(*LABEL_AT[years], f"{years} years of data", ha="left", fontsize=13, color=INK)
    ax.plot(RHO_UN, 100 * power_un[years], "o", color=colour, ms=8, mec="white", mew=1.5, zorder=3)
low, high = sorted(round(100 * p) for p in power_un.values())
ax.text(RHO_UN - 0.005, 15, f"{low}–{high}%", ha="right", va="bottom", fontsize=12.5, color=INK)

ax.axvline(RHO_UN, color=INK_SOFT, lw=1.2, ls=(0, (2, 3)), zorder=1)
ax.text(RHO_UN - 0.004, 97, f"Pace of the UN path\nfor Korea: ρ ≈ {RHO_UN:.2f}", ha="right", va="top",
        fontsize=12, color=INK)
ax.axhline(5, color=INK_SOFT, lw=1.5, ls=(0, (5, 4)))
ax.text(0.70, 6.5, "5%: false alarms, with no mean reversion at all", fontsize=12, color=INK_SOFT)
ax.set_xlim(0.695, 1.005)
ax.set_ylim(0, 100)
ax.set_xlabel("Persistence ρ  (1 = random walk: nothing pulls fertility back to a mean)")
ax.set_ylabel("Chance of detecting it (%)")
header(ax, "Probability that a Dickey-Fuller test (5% level) detects mean reversion that is really there")
footnote(fig, ax, f"Monte Carlo with {REPLICATIONS:,} simulated annual series per point. UN pace: from the WPP 2024 "
                  f"path for Korea, pulled toward {WORLD_MEAN}.")
save(fig, "unit_root_power")
