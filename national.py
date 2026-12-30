"""NHAMCS emergency department public-use files, 2018–2022."""

from copy import copy
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def layout(year):
    """Zero-based, half-open offsets from the annual NCHS ED record layouts."""
    shift = 2 if year == 2022 else 0
    tail = shift + (78 if year == 2018 else 0)
    fields = {
        "VMONTH": (0, 2), "VDAYR": (2, 3), "ARRTIME": (3, 7),
        "WAITTIME": (7, 11), "LOV": (11, 15), "AGE": (15, 18),
        "SEX": (24, 25), "ETHUN": (25, 27), "RACEUN": (28, 30),
        "RACERETH": (31, 32), "ARREMS": (32, 34), "PAYTYPER": (45, 47),
        "IMMEDR": (66, 68), "RFV1": (72, 77),
    }
    disposition = {
        "ADMITHOS": (496, 497), "OBSHOS": (497, 498), "OBSDIS": (498, 499),
        "ADMIT": (500, 502), "AGEFL": (535, 537), "ETHNICFL": (539, 540),
        "RACERFL": (540, 541), "HOSPCODE": (541, 544),
    }
    survey = {
        "EDPRIM": (553, 555), "BOARD": (569, 571), "BOARDHOS": (571, 573),
        "EMEDRES": (623, 625), "REGION": (625, 626), "MSA": (626, 627),
        "YEAR": (2338, 2342), "CSTRATM": (2342, 2350), "CPSUM": (2350, 2356),
        "PATWT": (2356, 2367), "EDWT": (2367, 2376), "BOARDED": (2376, 2380),
    }
    for group, offset in ((disposition, shift), (survey, tail)):
        for name, (i, j) in group.items():
            fields[name] = (i + offset, j + offset)
    return fields


def getdata():
    source = Path(os.environ["NHAMCS_DIR"])
    files = {p.name.lower(): p for p in source.iterdir() if p.is_file()}
    frames = []
    for year in range(2018, 2023):
        name = f"ed{year}.zip"
        if name not in files:
            raise FileNotFoundError(name)
        with ZipFile(files[name]) as archive:
            member, = [m for m in archive.infolist() if not m.is_dir()]
            records = archive.read(member).splitlines()
        columns = {}
        for field, (i, j) in layout(year).items():
            values = pd.Series([line[i:j].strip() for line in records])
            parsed = pd.to_numeric(values, errors="coerce" if field == "EDWT" else "raise")
            columns[field] = parsed.fillna(-9)
        if not columns["YEAR"].eq(year).all():
            raise ValueError(f"Unexpected survey year in {name}")
        frames.append(pd.DataFrame(columns).assign(year=year))
    return pd.concat(frames, ignore_index=True)


class Design:
    """Stratified PSU design with zero contributions outside each domain."""

    def __init__(self, f, yearsplit=False):
        strata = ["year", "CSTRATM"] if yearsplit else ["CSTRATM"]
        self.w = f.PATWT.to_numpy(float)
        self.s = f.groupby(strata, sort=True).ngroup().to_numpy()
        self.p = f.groupby(strata + ["CPSUM"], sort=True).ngroup().to_numpy()
        self.ps = self.s[np.unique(self.p, return_index=True)[1]]
        self.nps = len(self.ps)
        self.n = np.bincount(self.ps)
        if self.n.min() < 2:
            raise ValueError("Fewer than two PSUs in a stratum")
        self.df = self.nps - len(self.n)
        self.ids = f.index
        self.years = f.year.nunique()

    def subset(self, idx):
        result = copy(self)
        k = self.ids.get_indexer(idx)
        if np.any(k < 0):
            raise IndexError("Unknown survey record")
        result.p, result.w, result.s = self.p[k], self.w[k], self.s[k]
        result.ids = idx
        return result

    def residuals(self, z):
        totals = np.bincount(self.p, weights=z, minlength=self.nps)
        means = np.bincount(self.ps, weights=totals) / self.n
        return np.sqrt((self.n / (self.n - 1))[self.ps]) * (totals - means[self.ps])

    def var(self, z):
        return np.square(self.residuals(z)).sum()

    def ratio(self, y, x, scale=100):
        denominator = self.w @ x
        if denominator <= 0:
            return np.nan, np.nan
        q = (self.w @ y) / denominator
        se = np.sqrt(self.var(self.w * (y - q * x) / denominator))
        return q * scale, se * scale

    def df_sub(self, mask):
        return np.unique(self.p[mask]).size - np.unique(self.s[mask]).size

    def total(self, y):
        return (self.w * y).sum() / self.years, np.sqrt(self.var(self.w * y)) / self.years


a = getdata()
a["adult"] = a.AGE.ge(18) & a.ADMITHOS.eq(1) & a.OBSHOS.eq(0) & a.OBSDIS.eq(0)
a["ok"] = a.adult & a.BOARDED.ge(0) & a.LOV.ge(a.BOARDED)
x = a.loc[a.adult].copy()
d = x.loc[x.ok].copy()
full = Design(a)
dy = Design(a, yearsplit=True)
D = full.subset(d.index)
assert (len(a), len(x), len(d)) == (86864, 9060, 6907)
assert len(D.n) == 24 and D.nps == 492 and np.all(D.w > 0)

