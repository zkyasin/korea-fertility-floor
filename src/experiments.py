"""Experiments with the re-implemented UN model (minitfr.py). Run after the three fits.

- hindcast coverage, against the UN's intervals as published (experiment 2, slide 9)
- prior sensitivity of the long-run level mu_bar (experiment 2, slide 10)
- fertility to 2100, our model against the UN (backup)
- world population, countries independent or hit by a common shock (backup)
- Korea without the rebound: Phase III as a random walk (experiment 4, slide 12)

Numbers go to results/results.json. Population: cohort-component projection with UN mortality,
migration, age pattern of fertility and sex ratio at birth (medians), from the 2023 population.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadr
from matplotlib.lines import Line2D

from common import (DATA, INK, INK_SOFT, JUMP_OFF, KOREA, NEUTRAL, OBSERVED, OURS, OURS_LIGHT, RESULTS,
                    SLIDES, UN, fig_size, footnote, forecasts_2020_25, header, save, use_chart_style)

use_chart_style()
read = lambda table: list(pyreadr.read_r(str(DATA / "wpp2024" / f"{table}.rda")).values())[0]
quantiles = lambda x: [float(np.median(x))] + np.quantile(x, [.025, .975]).round(2).tolist()
mean_ci = lambda x: [float(np.mean(x))] + np.quantile(x, [.025, .975]).round(3).tolist()
full, hind, wide = (np.load(RESULTS / f"{run}.npz") for run in ("full", "hindcast", "wide_prior"))
codes, F = full["codes"], full["F"]  # F: TFR, countries x five-year periods 1950-55 ... 2020-25
C = len(codes)
k = int(np.where(codes == KOREA)[0][0])
pers = [f"{y}-{y + 5}" for y in range(2025, 2100, 5)]  # projected periods
xs_hist, xs_p = np.arange(1952.5, 2025, 5), np.arange(2027.5, 2100, 5)  # mid-periods
res = {"rhat_full": str(full["rhat"]), "rhat_hindcast": str(hind["rhat"])}

# ---- Hindcast (experiment 2). Fitted up to 2000-05, forecasts 2005-10 ... 2020-25.
P = hind["proj"]
truth = F[:, 11:15]
lo95, hi95 = np.quantile(P, .025, 0), np.quantile(P, .975, 0)
inside95 = (truth >= lo95) & (truth <= hi95)
inside80 = (truth >= np.quantile(P, .1, 0)) & (truth <= np.quantile(P, .9, 0))
median = np.median(P, 0)
low = F[:, 10] < 2.1  # below replacement in 2000-05
un_realtime = {}  # the UN's 95% intervals as published, countries below 2.1 at the edition's last estimate
for edition in JUMP_OFF:
    rows = [r for r in forecasts_2020_25(edition) if r["start"] < 2.1]
    un_realtime[edition] = round(sum(r["lo95"] <= r["observed"] <= r["hi95"] for r in rows) / len(rows), 3)
res["validation"] = {
    "bayes_95": inside95.mean(0).round(3).tolist(),
    "bayes_80": inside80.mean(0).round(3).tolist(),
    "pm05_band": ((truth >= median - 0.5) & (truth <= median + 0.5)).mean(0).round(3).tolist(),
    "bayes_95_lowfert": inside95[low].mean(0).round(3).tolist(),
    "n_lowfert": int(low.sum()),
    "low_miss_below": (truth < lo95)[low].mean(0).round(3).tolist(),
    "low_miss_above": (truth > hi95)[low].mean(0).round(3).tolist(),
    "un_realtime_95_below_replacement_2020_25": un_realtime,
}
v = res["validation"]

fig, ax = plt.subplots(figsize=fig_size((10, 5.6), slides=(8.8, 4.3)))
h = np.array([5, 10, 15, 20])
ax.axhline(95, color=INK_SOFT, lw=1, ls="--")
ax.text(12.5, 96, "nominal 95%", ha="center", va="bottom", color=INK_SOFT, fontsize=13 if SLIDES else 11.5)
ax.plot(h, 100 * np.array(v["bayes_95_lowfert"]), "-^", color=OURS, lw=2.6, ms=9,
        label=f"Our 95% intervals, the {v['n_lowfert']} countries below 2.1 in 2000–05")
ax.plot(h, 100 * np.array(v["bayes_95"]), "-o", color=OURS_LIGHT, lw=2, ms=7, label="Our 95% intervals, all countries")
if not SLIDES:  # the slide keeps the three series that carry the message
    ax.axhline(80, color=INK_SOFT, lw=1, ls=":")
    ax.text(12.5, 79, "nominal 80%", ha="center", va="top", color=INK_SOFT, fontsize=11.5)
    ax.plot(h, 100 * np.array(v["bayes_80"]), "-s", color=OURS_LIGHT, lw=1.6, ms=6, alpha=.55,
            label="Our 80% intervals, all countries")
    ax.plot(h, 100 * np.array(v["pm05_band"]), "--D", color=NEUTRAL, lw=1.5, ms=6, label="±0.5 child around our median")
un_points = 100 * np.array(list(un_realtime.values()))
ax.plot(np.full(len(un_points), 20.7), un_points, "o", color=UN, ms=9, mec="white", mew=1.2, zorder=4,
        label="UN 95% intervals as published, below 2.1 (2012–19 editions)")
ax.text(20.3, un_points.max() + 3, f"UN, real time:\n{un_points.min():.0f}–{un_points.max():.0f}%",
        ha="right", va="bottom", fontsize=14 if SLIDES else 12, color=UN)
ax.set_xticks(h, ["2005–10", "2010–15", "2015–20", "2020–25"])
ax.set_xlim(3.8, 21.6)
ax.set_ylim(40, 102)
ax.set_ylabel("Share of countries covered (%)")
ax.set_xlabel("Forecast period (our model fitted to data up to 2000–05)")
ax.legend(loc="lower left", fontsize=12.5 if SLIDES else 11)
header(ax, "Hindcast coverage of our re-implementation, against the UN's intervals as published")
footnote(fig, ax, "Sources: our NumPyro re-implementation of the UN model; UN World Population Prospects 2012-2024.")
save(fig, "validation")

# ---- Prior sensitivity (experiment 2): posterior of the world mean of the long-run level, mu_bar
res["mu_bar"] = {"B2.1": mean_ci(full["mu_bar"]), "B4": mean_ci(wide["mu_bar"]), "hind": mean_ci(hind["mu_bar"]),
                 "rho": mean_ci(full["rho"]), "n_phase3_full": int(full["in3"].sum())}
fig, ax = plt.subplots(figsize=fig_size((10, 5.4), slides=(8.8, 4.3)))
bins = np.linspace(0.5, 2.5, 60)
ax.hist(full["mu_bar"], bins, density=True, color=OURS_LIGHT, alpha=.85, rwidth=.9,
        label="Ours, prior U(0, 2.1) as the UN")
ax.hist(wide["mu_bar"], bins, density=True, histtype="step", color=OURS, lw=2.2, label="Ours, prior U(0, 4)")
ax.hist(hind["mu_bar"], bins, density=True, histtype="step", color=NEUTRAL, lw=1.6, ls="--",
        label="Ours, data up to 2005 only")
ax.axvline(1.62, color=UN, lw=2.2)
ax.axvline(2.1, color=INK, lw=1.2)
handles = ax.get_legend_handles_labels()[0] + [
    Line2D([], [], color=UN, lw=2.2, label="UN, WPP 2024: 1.62"),
    Line2D([], [], color=INK, lw=1.2, label="Replacement level, 2.1")]
ax.legend(handles=handles, loc="upper left", fontsize=13 if SLIDES else 11, frameon=True, facecolor="white",
          edgecolor="none", framealpha=1)
ax.set_ylim(0, ax.get_ylim()[1] * (1.6 if SLIDES else 1.45))
ax.set_xlabel(r"World mean of the long-run fertility level, $\bar{\mu}$ (children per woman)")
ax.set_ylabel("Density")
header(ax, "Posterior of the world mean of the long-run fertility level")
footnote(fig, ax, "Source: our NumPyro re-implementation of the UN model, fitted to UN WPP 2024.")
save(fig, "mu_prior")

# ---- Fertility to 2100, our model against the UN, four countries
un = read("tfrproj5dt")
fig, axs = plt.subplots(1, 4, figsize=fig_size((16, 4.4), slides=(14.5, 4.0)))
res["tfr2098"] = {}
for ax, (name, code) in zip(axs, {"France": 250, "Nigeria": 566, "China": 156, "South Korea": KOREA}.items()):
    i = int(np.where(codes == code)[0][0])
    draws = full["proj"][:, i, :]
    u = un[(un.country_code == code) & un.period.isin(pers)].sort_values("year")
    ax.fill_between(xs_p, np.quantile(draws, .025, 0), np.quantile(draws, .975, 0), color=OURS, alpha=.2, lw=0)
    ax.plot(xs_p, np.median(draws, 0), color=OURS, lw=2.2, label="Our median and 95%")
    ax.plot(xs_p, u.tfr, color=UN, lw=1.8, label="UN WPP 2024 median")
    ax.plot(xs_p, u.tfr_95l, color=UN, lw=1.3, ls="--")
    ax.plot(xs_p, u.tfr_95u, color=UN, lw=1.3, ls="--", label="UN WPP 2024 95%")
    ax.plot(xs_p, u.tfr_low, color=NEUTRAL, lw=1.2, ls=":")
    ax.plot(xs_p, u.tfr_high, color=NEUTRAL, lw=1.2, ls=":", label="UN ±0.5 variants")
    ax.plot(xs_hist, F[i], color=OBSERVED, lw=2, label="Observed")
    ax.set_title(name, loc="center", fontsize=14, color=INK)
    ax.set_ylim(0, {566: max(7.2, F[i].max() + .3), 156: 7.2}.get(code, 3.5))
    ax.set_xticks([1950, 2000, 2050, 2100])
    res["tfr2098"][name] = {"mine": quantiles(draws[:, -1]),
                            "un": [float(u.tfr.iloc[-1]), float(u.tfr_95l.iloc[-1]), float(u.tfr_95u.iloc[-1])]}
axs[0].set_ylabel("Children per woman")
axs[0].legend(loc="upper right", fontsize=10)
footnote(fig, axs[0], "Sources: our NumPyro re-implementation; UN World Population Prospects 2024.")
save(fig, "fans")

# ---- Cohort-component projection: 21 five-year age groups (the last one open), 15 steps from 2023.
pop = read("popAge1dt")
pop = pop[(pop.year == 2023) & pop.country_code.isin(codes)]
pop["group"] = np.minimum(pop.age // 5, 20)
by_age = lambda col: pop.pivot_table(index="country_code", columns="group", values=col,
                                     aggfunc="sum").reindex(codes).fillna(0).values
PF0, PM0 = by_age("popF"), by_age("popM")
mx = read("mx5dt")
mx = mx[mx.country_code.isin(codes) & mx.period.isin(pers)]
ages = ["0", "1"] + [str(a) for a in range(5, 100, 5)] + ["100+"]


def survival(sex):
    """Survival ratios (countries, periods, 22): births to 0-4, each age group to the next, open group."""
    out = np.zeros((C, 15, 22))
    n = np.array([1, 4] + [5] * 19)  # width of the life-table age groups
    a = np.array([0.1, 1.5] + [2.5] * 19)  # years lived in the group by those who die in it
    for p, period in enumerate(pers):
        m = mx[mx.period == period].pivot(index="country_code", columns="age", values=sex).reindex(codes)[ages].values
        q = np.minimum(n * m[:, :21] / (1 + (n - a) * m[:, :21]), 1)
        l = np.ones((C, 22))
        for j in range(21):
            l[:, j + 1] = l[:, j] * (1 - q[:, j])
        L = n * l[:, 1:] + a * (l[:, :21] - l[:, 1:])
        L_open = l[:, 21] / np.maximum(m[:, 21], 1e-6)
        L5 = np.concatenate([(L[:, 0] + L[:, 1])[:, None], L[:, 2:], L_open[:, None]], 1)
        S = np.divide(L5[:, 1:], L5[:, :-1], out=np.zeros_like(L5[:, 1:]), where=L5[:, :-1] > 0)
        last = L5[:, 19] + L5[:, 20]
        S_open = np.divide(L5[:, 20], last, out=np.zeros_like(last), where=last > 0)
        out[:, p, :] = np.concatenate([(L5[:, 0] / 5)[:, None], S[:, :19], S_open[:, None], np.zeros((C, 1))], 1)
    return out


SF, SM = survival("mxF"), survival("mxM")
pa = read("percentASFR5dt")
pa = pa[pa.country_code.isin(codes) & pa.period.isin(pers)]
PAS = np.stack([pa[pa.period == p].pivot(index="country_code", columns="age", values="pasfr")
                .reindex(codes).values / 100 for p in pers], 1)
sr = read("sexRatio5dt")
sr = sr[sr.country_code.isin(codes) & sr.period.isin(pers)]
SRB = np.stack([sr[sr.period == p].set_index("country_code").srb.reindex(codes).values for p in pers], 1)
mg = read("migprojAge5dt")
mg = mg[mg.country_code.isin(codes) & mg.period.isin(pers)]
groups = [f"{a}-{a + 4}" for a in range(0, 100, 5)] + ["100+"]
migrants = lambda col: np.stack([mg[mg.period == p].pivot(index="country_code", columns="age", values=col)
                                 .reindex(codes)[groups].fillna(0).values for p in pers], 1)
MF, MM = migrants("migF"), migrants("migM")
for A in (SF, SM, PAS):
    A[np.isnan(A)] = 0
SRB[np.isnan(SRB)] = 1.05


def ccm(TFR):
    """Total population (draws, countries, 16 dates: 2023, 2028, ..., 2098) for TFR (draws, countries, 15)."""
    pf, pm = np.repeat(PF0[None], len(TFR), 0), np.repeat(PM0[None], len(TFR), 0)
    total = [pf.sum(-1) + pm.sum(-1)]
    for p in range(15):
        sf, sm = SF[None, :, p, :], SM[None, :, p, :]
        nf, nm = np.zeros_like(pf), np.zeros_like(pm)
        nf[..., 1:20] = pf[..., 0:19] * sf[..., 1:20]
        nm[..., 1:20] = pm[..., 0:19] * sm[..., 1:20]
        nf[..., 20] = (pf[..., 19] + pf[..., 20]) * sf[..., 20]
        nm[..., 20] = (pm[..., 19] + pm[..., 20]) * sm[..., 20]
        women = 0.5 * (pf[..., 3:10] + nf[..., 3:10])  # women aged 15-49, mid-period
        births = 5 * (TFR[:, :, p, None] * PAS[None, :, p, :] / 5 * women).sum(-1)
        srb = SRB[None, :, p]
        nf[..., 0] = births / (1 + srb) * sf[..., 0]
        nm[..., 0] = births * srb / (1 + srb) * sm[..., 0]
        pf = np.maximum(nf + MF[None, :, p, :], 0)
        pm = np.maximum(nm + MM[None, :, p, :], 0)
        total.append(pf.sum(-1) + pm.sum(-1))
    return np.stack(total, -1)


# Check: the UN median TFR should give back the UN median population.
un_median_tfr = np.stack([un[un.period == p].set_index("country_code").tfr.reindex(codes).values for p in pers], 1)
unpop = read("popproj1dt")
unpop["pop"] = unpop.popM + unpop.popF
un_world = unpop[unpop.country_code == 900].set_index("year")
res["ccm_check"] = {"my_ccm_world_2098_with_UN_median_TFR_bn": float(ccm(un_median_tfr[None])[0, :, -1].sum() / 1e6),
                    "UN_world_2098_median_bn": float(un_world.loc[2098, "pop"] / 1e6)}

# ---- World population, 1,000 draws, countries independent or with a common shock
sub = np.random.default_rng(0).choice(full["proj"].shape[0], 1000, replace=False)
pop_indep = ccm(full["proj"][sub].astype(float))
world_indep, world_common = pop_indep.sum(1) / 1e6, ccm(full["projc"][sub].astype(float)).sum(1) / 1e6  # billions
years = np.arange(2023, 2099, 5)
res["world2098"] = {"indep": quantiles(world_indep[:, -1]), "corr": quantiles(world_common[:, -1]),
                    "UN": [float(un_world.loc[2098, c] / 1e6) for c in ("pop", "pop_95l", "pop_95u")]}

fig, ax = plt.subplots(figsize=fig_size((10, 5.6), slides=(8.8, 4.3)))
yu = np.arange(2024, 2101)
ax.fill_between(yu, un_world.loc[yu, "pop_low"] / 1e6, un_world.loc[yu, "pop_high"] / 1e6,
                color=NEUTRAL, alpha=.10, lw=0)
ax.plot(yu, un_world.loc[yu, "pop_low"] / 1e6, color=NEUTRAL, lw=1.3, ls=":")
ax.plot(yu, un_world.loc[yu, "pop_high"] / 1e6, color=NEUTRAL, lw=1.3, ls=":", label="UN ±0.5-child variants")
ax.plot(yu, un_world.loc[yu, "pop_95l"] / 1e6, color=UN, lw=1.6, ls="--")
ax.plot(yu, un_world.loc[yu, "pop_95u"] / 1e6, color=UN, lw=1.6, ls="--", label="UN WPP 2024 95%")
ax.fill_between(years, np.quantile(world_common, .025, 0), np.quantile(world_common, .975, 0), color=OURS, alpha=.15,
                lw=0, label="Ours, with a common shock, 95%")
ax.fill_between(years, np.quantile(world_indep, .025, 0), np.quantile(world_indep, .975, 0), color=OURS, alpha=.38,
                lw=0, label="Ours, countries independent, 95%")
ax.plot(years, np.median(world_indep, 0), color=OURS, lw=2.2, label="Our median")
ax.plot(yu, un_world.loc[yu, "pop"] / 1e6, color=UN, lw=1.8, label="UN median")
ax.set_ylabel("World population (billions)")
ax.set_xlim(2023, 2100)
ax.legend(loc="upper left", fontsize=10.5)
header(ax, "World population: only fertility random, mortality and migration at UN medians")
footnote(fig, ax, "Sources: our NumPyro re-implementation; UN World Population Prospects 2024.")
save(fig, "world")

# ---- Experiment 4: Korea without the rebound, same random draws as the standard run
no_pull = full["proj_korea_no_pull"].astype(float)
tfr_no_pull = full["proj"][sub].astype(float)
tfr_no_pull[:, k, :] = no_pull[sub]
korea_with, korea_without = pop_indep[:, k, :] / 1e3, ccm(tfr_no_pull)[:, k, :] / 1e3  # millions
un_korea = unpop[unpop.country_code == KOREA].set_index("year")
csv = pd.read_csv(DATA / "wpp2024" / "WPP2024_TotalPopulationBySex.csv.gz",
                  usecols=["LocID", "Variant", "Time", "PopTotal"], low_memory=False)
csv = csv[csv.LocID == KOREA]
medium = csv[csv.Variant == "Medium"].set_index("Time").PopTotal / 1e3
constant = pd.concat([medium.loc[[2023]],  # the variants start in 2024, from the 2023 estimate
                      csv[csv.Variant == "Constant fertility"].set_index("Time").PopTotal / 1e3])
res["korea_no_pull"] = {
    "tfr2098_with": quantiles(full["proj"][:, k, -1]), "tfr2098_without": quantiles(no_pull[:, -1]),
    "tfr2098_without_share_below_1": float((no_pull[:, -1] < 1).mean()),
    "pop2023_m": float(korea_with[0, 0]),
    "pop2098_with_m": quantiles(korea_with[:, -1]), "pop2098_without_m": quantiles(korea_without[:, -1]),
    "UN_pop2098_m": [float(un_korea.loc[2098, c] / 1e3) for c in ("pop", "pop_95l", "pop_95u")],
    "UN_constant_fertility_pop2098_m": float(constant.loc[2098]),
}


def draw(ax, x, with_pull, without_pull, start=None):
    """Our model: with the pull as a band and a line, without it as dashed lines."""
    pad = (lambda a: np.r_[start, a]) if start is not None else (lambda a: a)
    ax.fill_between(x, pad(np.quantile(with_pull, .025, 0)), pad(np.quantile(with_pull, .975, 0)),
                    color=OURS, alpha=.2, lw=0)
    ax.plot(x, pad(np.median(with_pull, 0)), color=OURS, lw=2.4)
    for q in (.025, .975):
        ax.plot(x, pad(np.quantile(without_pull, q, 0)), color=NEUTRAL, lw=1.1, ls="--")
    ax.plot(x, pad(np.median(without_pull, 0)), color=INK_SOFT, lw=2.4, ls="--")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size((12, 5.6), slides=(8.8, 4.6)), gridspec_kw={"wspace": 0.28})
fig.subplots_adjust(top=0.74)
u = un[(un.country_code == KOREA) & un.period.isin(pers)].sort_values("year")
past = xs_hist >= 1985
xs_joined = np.r_[xs_hist[-1], xs_p]  # projections start from the 2020-25 estimate
ax1.plot(xs_hist[past], F[k][past], color=OBSERVED, lw=2.4)
ax1.plot(xs_joined, np.r_[F[k][-1], u.tfr.values], color=UN, lw=2)
draw(ax1, xs_joined, full["proj"][:, k, :], no_pull, start=F[k][-1])
ax1.set(ylim=(0, 2.6), xlim=(1985, 2100), xticks=[2000, 2050, 2100], ylabel="Children per woman")
ax1.set_title("Fertility", loc="center", fontsize=15 if SLIDES else 13.5)
ys, yf = np.arange(1985, 2024), np.arange(2023, 2101)
ax2.plot(ys, medium.loc[ys], color=OBSERVED, lw=2.4)
ax2.plot(yf, medium.loc[yf], color=UN, lw=2)
ax2.plot(yf, constant.loc[yf], color=UN, lw=1.6, ls=":")
draw(ax2, years, korea_with, korea_without)
ax2.set(ylim=(0, 60), xlim=(1985, 2100), xticks=[2000, 2050, 2100], ylabel="Population (millions)")
ax2.set_title("Population", loc="center", fontsize=15 if SLIDES else 13.5)
fig.legend(handles=[Line2D([], [], color=OBSERVED, lw=2.4, label="Observed"),
                    Line2D([], [], color=UN, lw=2, label="UN median"),
                    Line2D([], [], color=UN, lw=1.6, ls=":", label="UN, constant fertility"),
                    Line2D([], [], color=OURS, lw=2.4, label="Our model with the pull (band: 95%)"),
                    Line2D([], [], color=INK_SOFT, lw=2.4, ls="--", label="Our model without the pull (thin: 95%)")],
           loc="upper center", ncol=2, fontsize=13.5 if SLIDES else 10.5, bbox_to_anchor=(0.5, 1.03))
footnote(fig, ax1, "Without the pull: Phase III as a random walk for Korea (rho = 1), floored at 0.5 child as in "
                   "the UN model; same random draws.\nMortality and migration at UN medians. "
                   "Sources: our re-implementation; UN WPP 2024.")
save(fig, "korea_no_rebound")

with open(RESULTS / "results.json", "w") as file:
    json.dump(res, file, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
