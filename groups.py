"""Group-specific percentages, contrasts and sensitivity analyses."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta, chi2, f, norm, t

import national as survey


OUT = Path("groups")
TESTS = ("shift", "miss", "gap")
LIMITS = (0.025, 0.975)
D = survey.D


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")


def age_bands(age):
    return [
        ("18-44", age < 45),
        ("45-64", (age >= 45) & (age < 65)),
        ("65-74", (age >= 65) & (age < 75)),
        ("75+", age >= 75),
    ]


def national_groups():
    visits = survey.a.copy()
    visits["E"] = visits.ok & (visits.BOARDED > 240)
    visits["L"] = visits.ok & (visits.LOV > 480)
    visits["H"] = visits.ok & (visits.BOARDED >= 300)
    visits["M"] = visits.E & ~visits.L
    visits["G"] = visits.H & (visits.LOV - visits.BOARDED <= 180)
    visits["imputed"] = (visits.RACERFL == 1) | (visits.ETHNICFL == 1)
    visits["paired_w"] = visits.PATWT * visits.ok
    visits["ed_w"] = visits.EDWT.clip(lower=0)
    visits["psu"] = survey.full.p
    keys = ["year", "HOSPCODE"]
    units = visits.groupby(keys)
    totals = units[["PATWT", "ed_w", "ok", "paired_w"]].sum()
    assert units.psu.nunique().eq(1).all()
    totals["volume"] = totals.PATWT / totals.ed_w.replace(0, np.nan)
    visits = visits.join(totals[["volume"]], on=keys)
    pos = totals.loc[totals.ok > 0, "ok"]
    large = totals.ok >= 30
    size = dict(visits=len(visits), codes=len(totals), with_pair=len(pos),
                p25=pos.quantile(.25, interpolation="higher"),
                median=pos.quantile(.5, interpolation="higher"),
                p75=pos.quantile(.75, interpolation="higher"),
                maximum=pos.max(), ge30=large.sum(),
                pct_weight30=100 * totals.loc[large, "paired_w"].sum() / totals.paired_w.sum())

    visits["agegroup"] = pd.cut(visits.AGE, [18, 45, 65, 75, 110], right=False)
    visits["time"] = pd.cut(visits.ARRTIME, [-.5, 800, 1600, 2400], right=False)
    valid = visits.ARRTIME.between(0, 2359) & (visits.ARRTIME % 100 < 60)
    visits.loc[~valid, "time"] = None
    payer = visits.PAYTYPER.replace({6: 5, 4: 7})
    visits["paygrp"] = payer.mask(payer < 0, -1)
    p, r, v = visits.paygrp, visits.RACERETH, visits.volume
    # The first level is the reference. Additional levels are descriptive.
    groups = {
        "payer": [("Private", p == 1), ("Medicare", p == 2),
                  ("Medicaid/CHIP/state", p == 3), ("Self-pay/charity", p == 5),
                  ("Workers compensation/other", p == 7), ("Unknown", p == -1)],
        "race": [("Non-Hispanic White", r == 1), ("Non-Hispanic Black", r == 2),
                 ("Hispanic", r == 3), ("Non-Hispanic other", r == 4)],
        "age": age_bands(visits.AGE),
        "arrival": [("08-15", valid & visits.ARRTIME.between(800, 1559)),
                    ("00-07", valid & visits.ARRTIME.between(0, 759)),
                    ("16-23", valid & visits.ARRTIME.between(1600, 2359))],
        "volume": [("<25000", v < 25000), ("25000-<50000", (v >= 25000) & (v < 50000)),
                   ("50000-<75000", (v >= 50000) & (v < 75000)), ("75000+", v >= 75000)],
    }
    return visits[visits.adult], visits[visits.ok], groups, size


eligible, paired, levels, size_summary = national_groups()
eligible_design = survey.full.subset(eligible.index)
keep = eligible.ok.to_numpy()
E, L, M, H, G = (paired[k].to_numpy() for k in ("E", "L", "M", "H", "G"))
change = L.astype(float) - E


@dataclass
class Estimate:
    value: float
    influence: np.ndarray
    status: str = "ok"

    @property
    def se(self):
        return np.linalg.norm(self.influence)

    def __sub__(self, ref):
        status = "ok" if self.status == ref.status == "ok" else "unavailable"
        return Estimate(self.value - ref.value, self.influence - ref.influence, status)


def precision(p, se, n, df):
    """Screen national proportions using a Korn-Graubard interval."""
    if n < 30 or df < 8 or not 0 < p < 1 or se <= 0:
        return False
    eff = p * (1 - p) / se**2
    adjusted = min(n, eff * (t.ppf(.975, n - 1) / t.ppf(.975, df))**2)
    r, s = p * adjusted, (1 - p) * adjusted
    width = beta.ppf(.975, r + 1, s) - beta.ppf(.025, r, s + 1)
    return eff >= 30 and 0 < width < .30 and (width <= .05 or width <= 1.30 * p)


def rate(y, mask, design=D):
    y = np.asarray(y, float)
    n, m = mask.sum(), y[mask].sum()
    if min(m, n - m) < 11:
        return Estimate(np.nan, np.zeros(design.nps), "sparse")
    w = design.w * mask
    p = (w @ y) / w.sum()
    u = design.residuals(w * (y - p) / w.sum())
    valid = precision(p, np.linalg.norm(u), n, design.df_sub(mask))
    return Estimate(100 * p, 100 * u, "ok" if valid else "limited")


def put(row, metric, est):
    if est.status != "ok":
        row[metric + "_flag"] = est.status
        return
    row[metric] = est.value
    row[metric + "_lo"] = est.value - 1.96 * est.se
    row[metric + "_hi"] = est.value + 1.96 * est.se


def rule_rates(mask, design=D):
    ans = dict(E=rate(E, mask, design), L=rate(L, mask, design),
               miss=rate(M, mask & E, design), gap=rate(G, mask & H, design))
    ans["shift"] = ans["L"] - ans["E"]
    return ans


def contrasts(a, b):
    return {key: value - b[key] for key, value in a.items()}


def national_estimates():
    rows, comparisons, overall = [], [], []
    for field, categories in levels.items():
        count = 3 if field in ("payer", "race") else len(categories)
        valid = np.zeros(len(paired), bool)
        estimates = []
        for j, (label, selected) in enumerate(categories):
            sel = selected.loc[paired.index].to_numpy()
            adult = selected.loc[eligible.index].to_numpy()
            row = dict(src="NHAMCS", dim=field, level=label, n=sel.sum(), n_adult=adult.sum())
            # Complementary suppression for nested boarding groups.
            if (field != "payer" or j < count) and min(sum(sel & H), sum(sel & E & ~H)) >= 11:
                row["n_E"] = sum(sel & E)
                if field != "race" or j < 2:
                    row["n_H"] = sum(sel & H)
            result = rule_rates(sel)
            result["paired"] = rate(keep, adult, eligible_design)
            for key, value in result.items():
                put(row, key, value)
            rows.append(row)
            if j < count:
                valid |= sel
                estimates.append(result)
            if 0 < j < count:
                diff = contrasts(result, estimates[0])
                comp = dict(src="NHAMCS", dim=field, level=label, ref=categories[0][0])
                for key, value in diff.items():
                    put(comp, key, value)
                    if key in TESTS:
                        assert value.status == "ok" and value.se > 0
                        comp[key + "_p"] = 2 * norm.sf(abs(value.value / value.se))
                comparisons.append(comp)
        for key, mask in zip(TESTS, (valid, valid & E, valid & H)):
            differences = [r[key] - estimates[0][key] for r in estimates[1:]]
            values = np.array([v.value for v in differences])
            scores = np.stack([v.influence for v in differences])
            df = D.df_sub(mask)
            q = len(differences)
            stat = values @ np.linalg.solve(scores @ scores.T, values) / q
            overall.append(dict(src="NHAMCS", dim=field, metric=key, F=stat,
                                df1=q, df2=df, p=f.sf(stat, q, df)))
    return rows, comparisons, overall


def patient_bootstrap(person, indicators):
    patients, index = np.unique(person, return_inverse=True)
    n = len(patients)
    counts = np.stack([np.bincount(index, weights=z) for z in indicators], axis=1)
    draws = np.empty((2001, len(indicators)))
    draws[0] = counts.sum(axis=0)
    rng = np.random.default_rng(20261229)
    for start in range(1, len(draws), 32):
        batch = min(32, len(draws) - start)
        ids = rng.integers(0, n, size=(batch, n)) + np.arange(batch)[:, None] * n
        weights = np.bincount(ids.ravel(), minlength=n * batch).reshape(batch, n)
        draws[start:start + batch] = weights @ counts
    return draws


def bootstrap_ci(row, key, draws):
    row[key] = 100 * draws[0]
    row[key + "_lo"], row[key + "_hi"] = 100 * np.quantile(draws[1:], LIMITS)


def clinical_estimates():
    import clinical as mc

    labels = []
    with mc.check("visits.csv").open(encoding="utf-8-sig", newline="") as handle:
        for j, row in enumerate(csv.DictReader(handle)):
            assert j == mc.idx[row["CSN"]]
            if mc.full[j]:
                labels.append((row["Race"], row["Ethnicity"], row["Payor_class"]))
    race, ethnicity, payer = np.asarray(labels).T
    other = ethnicity == "Non-Hispanic/Non-Latino"
    categories = {
        "age": age_bands(mc.age[mc.full]),
        "race": [("Non-Hispanic White", other & (race == "White")),
                 ("Non-Hispanic Black", other & (race == "Black or African American")),
                 ("Hispanic", ethnicity == "Hispanic/Latino"),
                 ("Non-Hispanic Asian", other & (race == "Asian"))],
        "payer": [("Medicare", payer == "Medicare"), ("Medicaid", payer == "Medicaid")],
    }
    person = mc.person[mc.full]
    boarding = (mc.d[mc.full] - mc.f[mc.full]) / mc.k
    stay = (mc.d[mc.full] - mc.a[mc.full]) / mc.k
    rows, comparisons, overall, exclusions = [], [], [], []
    for field, groups in categories.items():
        indicators, records, rates = [], [], []
        for label, sel in groups:
            event, listed = sel & (boarding > 240), sel & (stay > 480)
            missed, waiting = event & ~listed, sel & (boarding >= 300)
            uncovered = waiting & (stay - boarding <= 180)
            cells = [sel, event, listed, missed, waiting, uncovered]
            complements = [waiting & ~uncovered, event & listed, listed & ~event, event & ~waiting]
            assert min(z.sum() for z in cells + complements) >= 11
            indicators.extend(cells)
            records.append(dict(src="MC-MED", dim=field, level=label, n=sel.sum(),
                                n_E=event.sum(), n_H=waiting.sum()))
        draws = patient_bootstrap(person, indicators)
        exclusions.append(dict(dim=field, excluded=len(person) - sum(r["n"] for r in records)))
        for j, row in enumerate(records):
            n, e, l, m, h, g = draws[:, 6*j:6*j + 6].T
            ratios = dict(E=e/n, L=l/n, shift=(l-e)/n, miss=m/e, gap=g/h)
            rates.append(ratios)
            for key, samples in ratios.items():
                bootstrap_ci(row, key, samples)
            rows.append(row)
            if j > 0:
                comp = dict(src="MC-MED", dim=field, level=row["level"], ref=records[0]["level"])
                for key, samples in contrasts(ratios, rates[0]).items():
                    bootstrap_ci(comp, key, samples)
                    if key in TESTS:
                        comp[key + "_p"] = 2 * norm.sf(abs(samples[0]) / samples[1:].std(ddof=1))
                comparisons.append(comp)
        for key in TESTS:
            diffs = np.column_stack([r[key] - rates[0][key] for r in rates[1:]])
            covariance = np.atleast_2d(np.cov(diffs[1:].T))
            stat = diffs[0] @ np.linalg.solve(covariance, diffs[0])
            df = diffs.shape[1]
            overall.append(dict(src="MC-MED", dim=field, metric=key, chisq=stat,
                                df1=df, p=chi2.sf(stat, df)))
    save("exclusions", exclusions)
    return rows, comparisons, overall


def holm(values):
    p = np.asarray(values)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def tests(comparisons, overall):
    records = [dict(src=r["src"], dim=r["dim"], level="Overall",
                    metric=r["metric"], p=r["p"]) for r in overall]
    for r in comparisons:
        for key in TESTS:
            records.append(dict(src=r["src"], dim=r["dim"], level=r["level"],
                                ref=r["ref"], metric=key, p=r[key + "_p"]))
    for row, adjusted in zip(records, holm([r["p"] for r in records])):
        row["holm_source"] = adjusted
    return records


def covariates(z, selection=False):
    def recode(*conditions):
        return np.select(conditions, np.arange(len(conditions)), len(conditions))

    ranges = [(10000, 10999), (11000, 13999), (14000, 14999),
              (15000, 16399), (16400, 19999), (50000, 59999)]
    cats = dict(age=z.agegroup, sex=z.SEX, ems=z.ARREMS,
                urgency=recode(z.IMMEDR.isin([1, 2]), z.IMMEDR.isin([3, 4, 5])),
                reason=recode(*(z.RFV1.between(lo, hi) for lo, hi in ranges)),
                year=z.year, region=z.REGION, msa=z.MSA, time=z.time)
    if selection:
        cats.update(race=z.RACERETH, imputed=z.imputed, payer=z.paygrp,
                    residency=z.EMEDRES, board=z.BOARD,
                    destination=recode(z.ADMIT.isin([1, 2]), z.ADMIT.isin([3, 4, 5]), z.ADMIT == 6),
                    wait=recode(z.WAITTIME.between(0, 15), z.WAITTIME.between(16, 30),
                                z.WAITTIME > 30))
    frame = pd.DataFrame(cats, index=z.index).astype("string")
    return pd.get_dummies(frame, drop_first=True, dtype=float).to_numpy()


def availability():
    design = eligible_design
    matrix = np.column_stack([np.ones(len(eligible)), covariates(eligible, selection=True)])
    allowed = eligible.time.notna().to_numpy()
    assert np.all(allowed[keep])
    weight = design.w * allowed / design.w[allowed].mean()
    penalty = np.eye(matrix.shape[1])
    penalty[0, 0] = 0
    theta = np.zeros(matrix.shape[1])
    for _ in range(60):
        prob = expit(matrix @ theta)
        hessian = matrix.T @ ((weight * prob * (1 - prob))[:, None] * matrix) + penalty
        score = (weight * (keep - prob)) @ matrix - penalty @ theta
        if np.max(np.abs(score)) < 1e-8:
            break
        theta += np.linalg.solve(hessian, score)
    else:
        raise ValueError("Availability model did not converge")
    # Include the contribution from estimation of the selection probabilities.
    gradient = np.linalg.solve(hessian, (matrix * (weight * (keep - prob))[:, None]).T)
    p = prob[keep]
    active = (p > .05) & (p < .95)

    def estimate(y, mask):
        w = D.w * mask / p.clip(.05, .95)
        value = (w @ y) / w.sum()
        residual = w * (y - value) / w.sum()
        correction = -((residual * (1 - p) * active) @ matrix[keep]) @ gradient
        correction[keep] += residual
        return Estimate(100 * value, 100 * design.residuals(correction))

    return estimate


codes = paired.groupby(["year", "HOSPCODE"]).ngroup().to_numpy()


def shared(group, ref):
    present = (np.bincount(codes, weights=group) > 0) & (np.bincount(codes, weights=ref) > 0)
    assert present.sum() >= 11
    return present[codes]


def regression(group, ref, within=False, adjust=False):
    active = group | ref
    if within:
        active &= shared(group, ref)
    w = D.w * active
    totals = np.bincount(codes, weights=w)

    def center(y):
        y = np.asarray(y, float)
        if within:
            means = np.bincount(codes, weights=w * y) / np.maximum(totals, 1e-20)
            return y - means[codes]
        return y - np.average(y, weights=w)

    if adjust:
        terms = np.column_stack([center(col) for col in covariates(paired).T])

    def partial(y):
        z = center(y)
        if adjust:
            coef = np.linalg.lstsq(np.sqrt(w[:, None]) * terms, np.sqrt(w) * z, rcond=1e-9)[0]
            z -= terms @ coef
        return z

    resid = partial(group)
    slope = w * resid / (resid @ (w * resid))

    def fit(y):
        val = partial(y)
        coefficient = slope @ val
        influence = slope * (val - coefficient * resid)
        return Estimate(100 * coefficient, 100 * D.residuals(influence))

    info = dict(n=active.sum(), codes=(totals > 0).sum(),
                coverage=100 * w.sum() / D.w[group | ref].sum())
    return fit, info


def overlap(label, group, ref):
    rows = []
    positive, recorded = paired.BOARDED.to_numpy() > 0, ~paired.imputed.to_numpy()
    samples = {"all": np.ones(len(paired), bool), "positive_B": positive}
    if label["field"] == "race":
        samples.update(unimputed=recorded, positive_unimputed=positive & recorded)
    for name, sample in samples.items():
        g, r = group & sample, ref & sample
        if not all(rate(y, z).status == "ok" for y in (E, L) for z in (g, r)):
            continue
        both = shared(g, r)
        current, info = regression(g, r, within=True)
        total = regression(g, r)[0](change)
        pooled = regression(g & both, r & both)[0](change)
        within = current(change)
        adjusted = regression(g, r, within=True, adjust=True)[0](change)
        row = dict(**label, scenario=name, n=info["n"], code_years=info["codes"],
                   support_weight=info["coverage"])
        for key, est in dict(total=total, common_pool=pooled, within=within,
                             within_adjusted=adjusted, loss_restrict=total-pooled,
                             loss_within=pooled-within, loss_total=total-within).items():
            put(row, key, est)
        rows.append(row)
    return rows


def bounds(label, category, reference):
    # For inconsistent intervals, use recorded length of stay in preference to boarding.
    b, stay = eligible.BOARDED.to_numpy(), eligible.LOV.to_numpy()
    low = np.select([stay > 480, stay >= 0, b > 480, b > 240, b >= 0],
                    [0, -(stay > 240).astype(int), 0, -1, 0], default=-1)
    high = np.select([stay > 480, stay >= 0, b > 240, b >= 0], [1, 0, 0, 1], default=1)
    low[keep] = high[keep] = change
    assert np.all(low <= high)
    g, r = (z.loc[eligible.index].to_numpy() for z in (category, reference))

    def endpoint(y, mask):
        w = eligible_design.w * mask
        val = (w @ y) / w.sum()
        u = eligible_design.residuals(w * (y - val) / w.sum())
        return Estimate(100 * val, 100 * u)

    row = dict(label)
    put(row, "lower", endpoint(low, g) - endpoint(high, r))
    put(row, "upper", endpoint(high, g) - endpoint(low, r))
    return row


def influence(label, g, r):
    estimates = []
    for unit in np.unique(D.p[g | r]):
        weights = D.w * (D.p != unit)
        estimates.append(100 * (np.average(change[g], weights=weights[g])
                                - np.average(change[r], weights=weights[r])))
    return dict(**label, observed_psus=len(estimates), loo_min=min(estimates), loo_max=max(estimates))


def sensitivity():
    zero = paired.BOARDED.to_numpy() == 0
    valid = ~paired.imputed.to_numpy()
    all_rows = np.ones(len(paired), bool)
    nested = survey.dy.subset(paired.index)
    select = availability()
    indicators = dict(imputed_race=paired.RACERFL == 1, imputed_ethnicity=paired.ETHNICFL == 1,
                      either=~valid, payer_unknown=paired.PAYTYPER < 0, zero_B=zero)
    coverage = []
    for name, y in indicators.items():
        row = dict(flag=name, n=y.sum(), denom=len(paired))
        put(row, "pct", rate(y, all_rows))
        coverage.append(row)
    save("coverage", coverage)

    parts = dict(E=E, L=L, rev=L & ~E, rev0=L & ~E & zero,
                 revpos=L & ~E & ~zero, onlyE=M, zero=zero)
    subsets = dict(primary=all_rows, recorded=valid, nozero=~zero, recorded_nozero=valid & ~zero,
                   year_psu=all_rows, t24=paired.LOV.to_numpy() <= 1440,
                   pre2020=paired.year.to_numpy() < 2020, from2020=paired.year.to_numpy() >= 2020)
    models = [("case_mix", False, True), ("same_code", True, False),
              ("case_mix_same_code", True, True)]
    results, components, omission, limits, units, common = [], [], [], [], [], []
    for field in ("race", "payer"):
        ref_name, reference = levels[field][0]
        for name, category in levels[field][1:3]:
            label = dict(field=field, level=name, ref=ref_name)
            g, r = (z.loc[paired.index].to_numpy() for z in (category, reference))
            means = [{k: rate(y, mask) for k, y in parts.items()} for mask in (g, r)]
            means.append(contrasts(*means))
            for who, stats in zip(("level", "ref", "difference"), means):
                row = dict(**label, sample=who)
                stats["shift"] = stats["L"] - stats["E"]
                net = stats["rev0"].value + stats["revpos"].value - stats["onlyE"].value
                assert np.isclose(stats["shift"].value, net)
                for key, est in stats.items():
                    put(row, key, est)
                components.append(row)
            for mode, subset in subsets.items():
                if field == "payer" and "recorded" in mode:
                    continue
                row = dict(**label, analysis=mode)
                design = nested if mode == "year_psu" else D
                for key, est in contrasts(rule_rates(g & subset, design),
                                          rule_rates(r & subset, design)).items():
                    put(row, key, est)
                results.append(row)
            row = dict(**label, analysis="ipw_valid_time")
            weighted = {}
            for key, y, mask in [("E", E, all_rows), ("L", L, all_rows), ("miss", M, E), ("gap", G, H)]:
                if all(rate(y, z & mask).status == "ok" for z in (g, r)):
                    weighted[key] = select(y, g & mask) - select(y, r & mask)
            weighted["shift"] = weighted["L"] - weighted["E"]
            for key, est in weighted.items():
                put(row, key, est)
            results.append(row)
            for mode, within, adjust in models:
                fit, info = regression(g, r, within, adjust)
                row = dict(**label, analysis=mode, **info)
                for key, y in [("E", E), ("L", L), ("shift", change)]:
                    put(row, key, fit(y))
                results.append(row)
            for year in range(2018, 2023):
                mask = paired.year.to_numpy() != year
                row = dict(**label, drop_year=year)
                stats = {k: rate(y, g & mask) - rate(y, r & mask) for k, y in [("E", E), ("L", L)]}
                stats["shift"] = stats["L"] - stats["E"]
                for key, est in stats.items():
                    put(row, key, est)
                omission.append(row)
            common.extend(overlap(label, g, r))
            limits.append(bounds(label, category, reference))
            units.append(influence(label, g, r))
    save("sensitivity", results)
    save("decomposition", components)
    save("overlap", common)
    save("omit_year", omission)
    save("bounds", limits)
    save("influence", units)


def main():
    OUT.mkdir(exist_ok=True)
    save("facilities", [size_summary])
    sensitivity()
    national = national_estimates()
    clinical = clinical_estimates()
    for name, a, b in zip(("groups", "contrasts", "omnibus"), national, clinical):
        save(name, a + b)
    family = tests(*national[1:]) + tests(*clinical[1:])
    assert len(family) == 81
    for row, adjusted in zip(family, holm([r["p"] for r in family])):
        row["holm_all"] = adjusted
    save("holm", family)


if __name__ == "__main__":
    main()
