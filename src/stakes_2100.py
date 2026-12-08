"""Slide 12 (experiment 4): what the rebound assumption is worth in people in 2100.

UN medium variant (fertility rebounds) against its constant-fertility variant (fertility stays at
its 2023 level), for Korea and for every country or area below 1.3 in 2023. Source: WPP 2024.
"""
import pandas as pd

from common import DATA, KOREA, read_annual_table

CHINA = 156
columns = ["LocID", "Location", "LocTypeName", "Variant", "Time", "PopTotal"]
pop = pd.read_csv(DATA / "wpp2024" / "WPP2024_TotalPopulationBySex.csv.gz", usecols=columns, low_memory=False)
pop = pop[pop.LocTypeName == "Country/Area"]
names = pop.drop_duplicates("LocID").set_index("LocID").Location


def population(variant, year):
    """Population in millions by UN country code."""
    rows = pop[(pop.Variant == variant) & (pop.Time == year)]
    return rows.set_index("LocID").PopTotal / 1000  # the file is in thousands


medium_2024 = population("Medium", 2024)
medium_2100, constant_2100 = population("Medium", 2100), population("Constant fertility", 2100)

tfr = read_annual_table("wpp2024", "tfr1dt")
tfr_2023 = tfr[(tfr.year == 2023) & (tfr.country_code < 900)].set_index("country_code").tfr.astype(float)
low = [int(c) for c in tfr_2023[tfr_2023 < 1.3].index if int(c) in medium_2100.index]

print(f"South Korea: {medium_2024[KOREA]:.2f} M in 2024; in 2100 {medium_2100[KOREA]:.2f} M (UN medium) "
      f"vs {constant_2100[KOREA]:.2f} M (fertility constant at its 2023 level)")
gap = medium_2100[low] - constant_2100[low]
print(f"{len(low)} countries or areas with TFR below 1.3 in 2023: {medium_2100[low].sum():.0f} M (medium) "
      f"vs {constant_2100[low].sum():.0f} M (constant), gap {gap.sum():.0f} M")
print(f"China: {medium_2100[CHINA]:.0f} M vs {constant_2100[CHINA]:.0f} M, gap {gap[CHINA]:.0f} M "
      f"({gap[CHINA] / gap.sum():.0%} of the total)")
print("Countries:", "; ".join(f"{names[c]} {tfr_2023[c]:.2f}" for c in sorted(low, key=lambda c: tfr_2023[c])))
