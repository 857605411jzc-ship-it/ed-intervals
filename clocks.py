"""MC-MED cohort characteristics, paired time origins and admission destinations."""

import csv
from datetime import date

import numpy as np

import clinical as c


def write(name, rows):
    with open(f"mc_{name}.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(record, name, samples):
    record[name] = samples[0]
    record[name + "_lo"], record[name + "_hi"] = np.quantile(samples[1:], [0.025, 0.975])


def flow():
    both = (c.o >= 0) & (c.j >= 0)
    admitted = c.ip
    invalid = admitted & both & ~c.valid_start
    outside = invalid & (c.d > c.a)
    eligible = admitted & c.valid_start
    no_order = eligible & (c.f < 0)
    recovered = c.full & ~c.paired
    prolonged = recovered & (c.d - c.f > 240 * c.k)
    short_stay = c.d - c.a <= 480 * c.k
    visit_prolonged = no_order & (c.d - c.o > 240 * c.k)
    groups = {
        "all": np.ones_like(admitted),
        "both_visit_fields": both,
        "identical_visit_fields": both & (c.o == c.j),
        "inpatient_or_icu": admitted,
        "inpatient": c.g == 1,
        "icu": c.g == 2,
        "missing_start": admitted & ~both,
        "unusable_interval": invalid,
        "missing_departure": invalid & (c.d < 0),
        "outside_interval": outside,
        "start_before_arrival": outside & (c.o < c.a),
        "start_after_departure": outside & (c.o > c.d),
        "valid_visit_interval": eligible,
        "no_order_in_interval": no_order,
        "order_outside_only": no_order & c.has_inpatient_order,
        "no_order_prolonged": visit_prolonged,
        "no_order_missed": visit_prolonged & short_stay,
        "observation_with_inpatient_order": eligible & (c.f >= 0) & c.obs,
        "paired": c.paired,
        "order_only": recovered,
        "order_only_missing_start": recovered & ~both,
        "order_only_outside": recovered & outside,
        "order_only_outside_hour": recovered & outside & (abs(c.f - c.o) == 60 * c.k),
        "order_only_prolonged": prolonged,
        "order_only_missed": prolonged & short_stay,
        "first_order": c.full,
        "first_order_age_65_plus": c.full & (c.age >= 65),
    }
    counts = [dict(group=name, visits=mask.sum(),
                   patients=len(np.unique(c.person[mask])) if name in {"all", "first_order"} else None)
              for name, mask in groups.items()]
    write("flow", counts)


def baseline():
    # Numeric key ordering for the paired comparisons, independent of row order.
    keys = []
    with c.check("visits.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            keys.append((int(row["MRN"]), row["Gender"], row["Means_of_arrival"],
                         row["Triage_acuity"][:1]))
    patient = np.array([v[0] for v in keys], dtype=np.int64)
    sex, mode, level = np.array([v[1:] for v in keys])[c.full].T
    age, dest = c.age[c.full], c.g[c.full]
    groups = {
        "age_18_44": (age >= 18) & (age < 45),
        "age_45_64": (age >= 45) & (age < 65),
        "age_65_74": (age >= 65) & (age < 75),
        "age_75_plus": age >= 75,
        "age_65_plus": age >= 65,
        "female": sex == "F",
        "male": sex == "M",
        "unknown": sex == "U",
        "ems": mode == "EMS",
        "self": mode == "Self",
        "other_arrival": ~np.isin(mode, ["EMS", "Self"]),
        "triage_1_2": np.isin(level, ["1", "2"]),
        "triage_3_5": np.isin(level, ["3", "4", "5"]),
        "triage_missing": level == "",
        "icu": dest == 2,
        "other_inpatient": dest == 1,
    }
    records = [dict(measure=key, n=mask.sum(), pct=100 * mask.mean(), years=None)
               for key, mask in groups.items()]
    for p in (25, 50, 75):
        value = np.percentile(age, p, method="inverted_cdf")
        records.append(dict(measure=f"age_p{p}", n=None, pct=None, years=value))
    write("baseline", records)
    return patient[c.paired]


def audit(patient):
    a, d, visit, first = (z[c.paired] for z in (c.a, c.d, c.o, c.f))
    offset = first - visit
    hour = 60 * c.k
    groups = {
        "all": np.ones_like(offset, dtype=bool),
        "minus60": offset == -hour,
        "plus60": offset == hour,
        "either60": abs(offset) == hour,
        "not60": abs(offset) != hour,
        "outside59_61": (abs(offset) < 59 * c.k) | (abs(offset) > 61 * c.k),
        "same": offset == 0,
    }
    rates, counts = [], []
    for i, (name, mask) in enumerate(groups.items()):
        columns = []
        for clock, start in (("visit", visit), ("first_ip", first)):
            boarding = (d[mask] - start[mask]) / c.k
            prior = (start[mask] - a[mask]) / c.k
            event = boarding > 240
            miss = event & (boarding + prior <= 480)
            excess = np.maximum(boarding - 240, 0)
            gap = np.minimum(excess, np.maximum(240 - prior, 0))
            columns.extend((event, miss))
            counts.append(dict(group=name, clock=clock, n=mask.sum(), events=event.sum(),
                               miss=miss.sum(), excess_min=excess.sum(), gap_min=gap.sum(),
                               gap_pct=100 * gap.sum() / excess.sum()))
        ev, mv, ef, mf = c.cluster_totals(patient[mask], columns, seed=20261229 + i)
        row = dict(group=name, n=mask.sum())
        interval(row, "visit", 100 * mv / ev)
        interval(row, "first_ip", 100 * mf / ef)
        interval(row, "diff_pp", 100 * mf / ef - 100 * mv / ev)
        rates.append(row)
    write("clock_counts", counts)
    write("clock_rates", rates)
    offset_bands(a, d, first, offset)


def offset_bands(arrival, departure, order, offset):
    month = np.array([date.fromordinal(int(day)).month for day in arrival // (1440 * c.k)])
    month[(month >= 5) & (month <= 8)] = 5
    bands = {
        "month": (month, {m: ("05-08" if m == 5 else f"{m:02d}") for m in np.unique(month)}),
        "utc_hour": (arrival // (360 * c.k) % 4, ["00-05", "06-11", "12-17", "18-23"]),
        "total_min": (np.digitize((departure - arrival) / c.k, [240, 480, 720], right=True),
                      ["0-240", "241-480", "481-720", "721+"]),
        "prior_min": (np.digitize((order - arrival) / c.k, [60, 120, 240]),
                      ["0-59", "60-119", "120-239", "240+"]),
        "boarding_min": (np.digitize((departure - order) / c.k, [60, 120, 241]),
                         ["0-59", "60-119", "120-240", "241+"]),
    }
    rows = []
    for field, (values, names) in bands.items():
        for category in np.unique(values):
            group = offset[values == category]
            n = group.size
            early = (group == -60 * c.k).sum()
            late = (group == 60 * c.k).sum()
            rows.append(dict(stratum=field, band=names[category], n=n, minus60=early,
                             plus60=late, minus_pct=100 * early / n, plus_pct=100 * late / n,
                             both_pct=100 * (early + late) / n))
    write("offsets", rows)


def destination():
    prior = (c.f[c.full] - c.a[c.full]) / c.k
    boarding = (c.d[c.full] - c.f[c.full]) / c.k
    icu = c.g[c.full] == 2
    columns, times = [], []
    for label, selected in (("icu", icu), ("ward", ~icu)):
        event = selected & (boarding > 240)
        hour = selected & (boarding >= 300)
        columns.extend((event, event & (prior + boarding <= 480), hour, hour & (prior <= 180)))
        for layer, mask in (("all", selected), ("event", event), ("hour", hour)):
            row = dict(group=label, layer=layer, n=mask.sum())
            for name, values in (("W", prior), ("B", boarding)):
                for p in (25, 50, 75, 90):
                    row[f"{name}_p{p}"] = np.percentile(values[mask], p, method="inverted_cdf")
            times.append(row)
    write("times", times)

    # The destination analysis reserves the first draw for the observed sample.
    sums = c.cluster_totals(c.person[c.full], columns, skip_first=True)
    estimates, records = [], []
    for label, (ev, missed, hour, gap) in zip(("icu", "ward"), np.split(sums, 2)):
        row = dict(group=label, ev=int(ev[0]), hn=int(hour[0]))
        rates = {"miss": 100 * missed / ev, "blind": 100 * gap / hour}
        for key, vector in rates.items():
            interval(row, key, vector)
        estimates.append(rates)
        records.append(row)
    row = dict(group="diff", ev=None, hn=None)
    for key in estimates[0]:
        interval(row, key, estimates[0][key] - estimates[1][key])
    records.append(row)
    write("destination", records)


def missed_duration():
    boarding = (c.d[c.full] - c.f[c.full]) / c.k
    total = (c.d[c.full] - c.a[c.full]) / c.k
    age = c.age[c.full]
    rows = []
    for min_age, cutoff in ((18, 240), (65, 180)):
        missed = boarding[(age >= min_age) & (boarding > cutoff) & (total <= 480)]
        row = dict(min_age=min_age, threshold=cutoff, missed=missed.size)
        for q in (25, 50, 75):
            value = np.percentile(missed, q, method="inverted_cdf")
            row[f"boarding_p{q}"] = value
            row[f"excess_p{q}"] = value - cutoff
        row["excess_60"] = (missed >= cutoff + 60).sum()
        row["excess_60_pct"] = 100 * row["excess_60"] / missed.size
        rows.append(row)
    write("missed_duration", rows)


if __name__ == "__main__":
    flow()
    audit(baseline())
    destination()
    missed_duration()
