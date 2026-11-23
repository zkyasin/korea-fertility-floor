"""Download the public UN data used by the project into data/ (run once, about 40 MB).

Every edition of the UN World Population Prospects (WPP) comes as an official data package from
the UN Population Division: wpp2010 to wpp2019 on CRAN (five-year periods), wpp2022 and wpp2024 on
GitHub (github.com/PPgp). The WPP 2024 population by scenario comes from the UN website.
"""
import io
import ssl
import tarfile
import urllib.request
from pathlib import Path

import certifi

from common import DATA

CRAN_PACKAGES = {
    "wpp2010": "wpp2010_1.2-0.tar.gz",
    "wpp2012": "wpp2012_2.2-1.tar.gz",
    "wpp2015": "wpp2015_1.1-3.tar.gz",
    "wpp2017": "wpp2017_1.2-3.tar.gz",
    "wpp2019": "wpp2019_1.1-1.tar.gz",
}
# TFR estimates, median projection and bounds of the 80% and 95% intervals.
FERTILITY_TABLES = {"tfr", "tfrprojMed", "tfrproj80l", "tfrproj80u", "tfrproj95l", "tfrproj95u"}
GITHUB_FILES = {
    "wpp2022": ["tfr1dt", "tfrproj1dt", "tfrproj5dt"],
    "wpp2024": ["tfr1dt", "tfrproj1dt", "tfrproj5dt",
                # inputs of the re-implemented model
                "tfr5dt", "countries", "popAge1dt", "popproj1dt", "mx5dt", "percentASFR5dt",
                "sexRatio5dt", "migprojAge5dt"],
}
POPULATION_CSV = ("https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/"
                  "CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz")
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def download(urls):
    """Content of the first URL that answers."""
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=180, context=SSL_CONTEXT) as response:
                return response.read()
        except OSError as error:  # try the next mirror
            last_error = error
    raise RuntimeError(f"download failed: {urls[-1]} ({last_error})")


for package, filename in CRAN_PACKAGES.items():
    folder = DATA / package
    if (folder / "tfrprojMed.txt").exists():
        continue
    folder.mkdir(parents=True, exist_ok=True)
    archive = download([f"https://cran.r-project.org/src/contrib/{filename}",
                        f"https://cran.r-project.org/src/contrib/Archive/{package}/{filename}"])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            if member.isfile() and path.parent.name == "data" and path.suffix == ".txt" \
                    and path.stem in FERTILITY_TABLES:
                (folder / path.name).write_bytes(tar.extractfile(member).read())
    print(package, "ok")

for package, tables in GITHUB_FILES.items():
    folder = DATA / package
    folder.mkdir(parents=True, exist_ok=True)
    for table in tables:
        if not (folder / f"{table}.rda").exists():
            content = download([f"https://raw.githubusercontent.com/PPgp/{package}/{branch}/data/{table}.rda"
                                for branch in ("main", "master")])
            (folder / f"{table}.rda").write_bytes(content)
    print(package, "ok")

population = DATA / "wpp2024" / "WPP2024_TotalPopulationBySex.csv.gz"
if not population.exists():
    population.write_bytes(download([POPULATION_CSV]))
print("population by scenario ok")
