"""MC-MED visit linkage, inpatient order times and patient-level resampling."""

import csv
import hashlib
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np


root = Path(os.environ["MCMED_DIR"])
k = 60_000_000  # Microseconds per minute
dispositions = {"Discharge": 0, "Inpatient": 1, "ICU": 2, "Observation": 3}
observation = {"PLACE IN OBSERVATION", "CONVERT INPATIENT TO OBSERVATION"}


@lru_cache(maxsize=None)
def check(base):
    """Verify against the release manifest if present."""
    path = root / base
    manifest = root.parent / "SHA256SUMS.txt"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig") as source:
            for line in source:
                if line.rstrip().endswith((" data/" + base, " *data/" + base)):
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if digest != line.split()[0].lower():
                        raise ValueError(f"Checksum mismatch for {base}")
                    break
            else:
                raise ValueError(f"No checksum for {base}")
    return path


def stamp(value):
    if value.strip().lower() in {"", "null", "none", "nan", "na", "nat"}:
        return -1
    t = datetime.fromisoformat(value.strip())
    if t.tzinfo:
        t = t.astimezone(timezone.utc)
    seconds = t.toordinal() * 86400 + t.hour * 3600 + t.minute * 60 + t.second
    return seconds * 1_000_000 + t.microsecond


def visits():
    index, people, values = {}, {}, []
    fields = ("Arrival_time", "Departure_time", "Admit_time", "Dispo_time")
    with check("visits.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index[row["CSN"]] = len(values)
            patient = people.setdefault(row["MRN"], len(people))
            values.append((patient, dispositions[row["ED_dispo"]], int(float(row["Age"])),
                           *(stamp(row[key]) for key in fields)))
    if len(values) != len(index):
        raise ValueError("Duplicate visit keys")
    return index, np.asarray(values, dtype=np.int64).T


def orders():
    first = np.full(len(idx), -1, dtype=np.int64)
    latest = first.copy()
    observed = np.zeros(len(idx), dtype=bool)
    inpatient = np.zeros(len(idx), dtype=bool)
    with check("orders.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows)[:4] != ["CSN", "Order_time", "Order_type", "Procedure_name"]:
            raise ValueError("Unexpected order fields")
        for key, when, category, name, *_ in rows:
            if category != "Admission":
                continue
            i = idx[key]
            if name in observation:
                observed[i] = True
            elif name == "ADMIT TO INPATIENT":
                inpatient[i] = True
                time = stamp(when)
                if a[i] <= time <= d[i] and time >= 0:
                    if first[i] < 0 or time < first[i]:
                        first[i] = time
                    latest[i] = max(latest[i], time)
    return first, latest, observed, inpatient


def cluster_totals(patients, columns, seed=20261229, skip_first=False):
    """Return totals in the observed sample and 2,000 patient bootstrap samples."""
    ids, membership = np.unique(patients, return_inverse=True)
    n = len(ids)
    sums = np.column_stack([np.bincount(membership, weights=v, minlength=n)
                            for v in columns])
    rng = np.random.default_rng(seed)
    if skip_first:
        rng.integers(0, n, size=n, dtype=np.int64)
    totals = np.empty((2001, sums.shape[1]))
    totals[0] = sums.sum(axis=0)
    for start in range(1, len(totals), 32):
        size = min(32, len(totals) - start)
        draws = rng.integers(0, n, size=(size, n), dtype=np.int64)
        draws += np.arange(size)[:, None] * n
        counts = np.bincount(draws.ravel(), minlength=size * n).reshape(size, n)
        totals[start:start + size] = counts @ sums
    return totals.T


def bootstrap(P, mat, fu):
    estimates = fu(cluster_totals(P, mat))
    return {name: (values[0], *np.quantile(values[1:], [0.025, 0.975]))
            for name, values in estimates.items()}


idx, (person, g, age, a, d, o, j) = visits()
ip = (g == 1) | (g == 2)
f, last, obs, has_inpatient_order = orders()
full = ip & (a >= 0) & (d > a) & (f >= 0) & ~obs
valid_start = (a >= 0) & (d > a) & (o >= a) & (o <= d) & (j >= a) & (j <= d)
paired = full & valid_start
