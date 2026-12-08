"""Slide 9 (experiment 2): why our hindcast covers far more than the UN's intervals did in real time.

The UN's 2019 edition forecast 2020-25 from its 2015-20 estimates. We refit our model at the same
jump-off, for the same countries (below 2.1 in that edition) and the same five-year horizon, twice:
on today's revised data and on the WPP 2019 data as published. The interval widths of the 20-year
hindcast of slide 9 (results/hindcast.npz, from minitfr.py) are compared with the UN's.
"""
import numpy as np

from common import JUMP_OFF, KOREA, RESULTS, forecasts_2020_25, read_period_table
from minitfr import fit, load_tfr, project


def score(lo, hi, truth):
    inside = (truth >= lo) & (truth <= hi)
    return f"{inside.mean():.0%} covered, {(truth < lo).mean():.0%} below, median width {np.median(hi - lo):.2f}"


def interval_2020_25(Fc):
    """Our 95% interval for 2020-25, fitted to the periods in Fc (up to 2015-20)."""
    info, U, s, _, _ = fit(Fc, 2.1)
    paths = project(Fc, info, U, s, 1)[:, :, 0]
    return np.quantile(paths, .025, 0), np.quantile(paths, .975, 0)


codes, names, periods, F = load_tfr()  # WPP 2024: 1950-55 ... 2020-25
row = {int(c): i for i, c in enumerate(codes)}
un = [r for r in forecasts_2020_25("wpp2019") if r["start"] < 2.1 and r["code"] in row]
idx = np.array([row[r["code"]] for r in un])
truth = F[idx, 14]

# The same countries' TFR to 2015-20 as published in WPP 2019 (today's values where it has none).
wpp2019 = read_period_table("wpp2019", "tfr")
F2019 = F[:, :14].copy()
known = [i for i, c in enumerate(codes) if int(c) in wpp2019.index]
F2019[known] = wpp2019.loc[[int(codes[i]) for i in known], list(periods[:14])].to_numpy(float)

print(f"Forecasts of 2020-25 from 2015-20, the {len(un)} countries below 2.1 in the UN's 2019 edition:")
print("  UN, WPP 2019 as published:      ", score(np.array([r["lo95"] for r in un]), np.array([r["hi95"] for r in un]), truth))
for label, Fc in [("ours, today's revised data:     ", F[:, :14]), ("ours, WPP 2019 data as published:", F2019)]:
    lo, hi = interval_2020_25(Fc)
    print(f"  {label}", score(lo[idx], hi[idx], truth))

revision = F[idx, 13] - F2019[idx, 13]
print(f"2015-20 estimates revised since WPP 2019: mean {revision.mean():+.3f}, down for {np.mean(revision < 0):.0%} "
      f"of these countries; Korea {F2019[row[KOREA], 13]:.2f} -> {F[row[KOREA], 13]:.2f}")

# Slide 9's hindcast forecasts 2020-25 twenty years ahead, with wider intervals than the UN's.
hindcast = np.load(RESULTS / "hindcast.npz")["proj"][:, :, 3]
low = F[:, 10] < 2.1
width = np.quantile(hindcast, .975, 0) - np.quantile(hindcast, .025, 0)
print(f"Median width of the 95% interval for 2020-25: our 20-year hindcast {np.median(width[low]):.2f}; UN", end="")
for edition in JUMP_OFF:
    rows = [r for r in forecasts_2020_25(edition) if r["start"] < 2.1]
    print(f", {edition[3:]} {np.median([r['hi95'] - r['lo95'] for r in rows]):.2f}", end="")
print()
