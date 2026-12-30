"""Weighted ED estimates, destination comparisons, and timing completeness."""

import numpy as np
import pandas as pd
from scipy.stats import beta, t

from national import D, Design, a, d, full, x


def save(name, rows):
    pd.DataFrame(rows).to_csv(f"survey_{name}.csv", index=False)


def interval(key, value, se):
    return {key: value, f"{key}_lo": value - 1.96 * se, f"{key}_hi": value + 1.96 * se}


def category(label, mask, design):
    values = np.asarray(mask, dtype=bool)
    return dict(category=label, n=values.sum(),
                **interval("pct", *design.ratio(values, np.ones_like(values))))


def baseline():
    admitted = a.ADMITHOS.eq(1)
    counts = {
        "visits": len(a),
        "admitted": admitted.sum(),
        "adult": (admitted & a.AGE.ge(18)).sum(),
        "eligible": len(x),
        "paired": len(d),
        "older": d.AGE.ge(65).sum(),
    }
    save("flow", [counts])
    bands = {
        "age_18_44": d.AGE.lt(45),
        "age_45_64": d.AGE.between(45, 64),
        "age_65_74": d.AGE.between(65, 74),
        "age_75_plus": d.AGE.ge(75),
        "age_65_plus": d.AGE.ge(65),
        "female": d.SEX.eq(1),
        "male": d.SEX.eq(2),
        "unknown_sex": d.SEX.lt(0),
        "ambulance": d.ARREMS.eq(1),
        "no_ambulance": d.ARREMS.eq(2),
        "unknown_mode": d.ARREMS.lt(0),
        "triage_1_2": d.IMMEDR.isin([1, 2]),
        "triage_3_5": d.IMMEDR.between(3, 5),
        "no_triage": d.IMMEDR.isin([0, 7]),
        "unknown_triage": d.IMMEDR.lt(0),
        "critical_care": d.ADMIT.eq(1),
        "step_down": d.ADMIT.eq(2),
        "other_bed": d.ADMIT.eq(6),
        "other_destination": d.ADMIT.between(3, 5),
        "unknown_destination": d.ADMIT.lt(0),
    }
    save("baseline", [category(name, flag, D) for name, flag in bands.items()])
    q = np.quantile(d.AGE, [.25, .5, .75], method="inverted_cdf", weights=D.w)
    save("age", [dict(zip(["p25", "p50", "p75"], q))])


def completeness():
    eligible = full.subset(x.index)
    b, stay, paired = x.BOARDED, x.LOV, x.ok
    no_pair = x.groupby(["year", "HOSPCODE"]).ok.transform("sum").eq(0)
    categories = {
        "paired": paired,
        "both_missing": (b < 0) & (stay < 0),
        "boarding_missing": (b < 0) & (stay >= 0),
        "stay_missing": (b >= 0) & (stay < 0),
        "inconsistent": (stay >= 0) & (b > stay),
        "zero": paired & (b == 0),
        "zero_long_stay": (b == 0) & (stay > 480),
        "positive": paired & (b > 0),
        "code_year_without_pair": no_pair,
        "code_minus_9": b == -9,
        "code_minus_7": b == -7,
    }
    rows = [category(label, mask, eligible) for label, mask in categories.items()]
    rows.append(category("zero_among_paired", d.BOARDED == 0, D))
    save("completeness", rows)

    # Retain stay when recorded times conflict. Add feasible nonmissed
    # events to minimize the ratio and feasible missed events to maximize it.
    event = paired & (b > 240)
    missed = event & (stay <= 480)
    long_stay_possible = ~paired & ((stay > 480) | ((stay < 0) & ((b < 0) | (b > 240))))
    missed_possible = ~paired & (
        stay.between(241, 480) | ((stay < 0) & ((b < 0) | b.between(241, 480)))
    )
    low = eligible.ratio(missed, event | long_stay_possible)[0]
    definite = event | ((stay < 0) & (b > 240))
    high = eligible.ratio(missed | missed_possible, definite | missed_possible)[0]
    save("omission_bounds", [dict(lower=low, upper=high)])


def precision(design, numerator, domain):
    p, se = design.ratio(numerator, domain, scale=1)
    n = domain.sum()
    df = design.df_sub(domain)
    size = p * (1 - p) / se**2
    adjusted = min(n, size * (t.ppf(.975, n - 1) / t.ppf(.975, df))**2)
    lo = beta.ppf(.025, adjusted * p, adjusted * (1 - p) + 1)
    hi = beta.ppf(.975, adjusted * p + 1, adjusted * (1 - p))
    width = hi - lo
    valid = min(n, size) >= 30 and df >= 8 and 0 < width < .3 and (
        width <= .05 or width <= 1.30 * p
    )
    return dict(n=n, numerator=numerator.sum(), **interval("pct", p * 100, se * 100),
                effective_n=min(n, size), df=df, kg_lo=100*lo, kg_hi=100*hi,
                meets_precision=valid)


def by_year():
    rates, coverage, averages = [], [], []
    for year, records in a.groupby("year"):
        admissions = records.loc[records.adult]
        paired = admissions.loc[admissions.ok]
        design = Design(records)
        pair_design = design.subset(paired.index)
        coverage.append(dict(
            year=year, eligible=len(admissions), paired=len(paired),
            paired_pct=np.average(admissions.ok, weights=admissions.PATWT) * 100,
            missing=admissions.BOARDED.lt(0).sum(),
            zero=paired.BOARDED.eq(0).sum(),
            zero_long_stay=(paired.BOARDED.eq(0) & paired.LOV.gt(480)).sum(),
        ))
        all_pairs = np.ones(len(paired), bool)
        boarding = paired.BOARDED.to_numpy() > 240
        stay = paired.LOV.to_numpy() > 480
        for name, num, den in (("boarding", boarding, all_pairs),
                               ("stay", stay, all_pairs),
                               ("omission", boarding & ~stay, boarding)):
            rates.append(dict(year=year, outcome=name, **precision(pair_design, num, den)))
    save("yearly_completeness", coverage)
    save("yearly_rates", rates)
    event = d.BOARDED.to_numpy() > 240
    missed = event & (d.LOV.to_numpy() <= 480)
    for label, mask in (("paired", np.ones(len(d), bool)), ("boarding", event),
                        ("missed", missed)):
        averages.append(dict(outcome=label, n=mask.sum(), **interval("visits", *D.total(mask))))
    save("annual_means", averages)


def missed_durations():
    b = d.BOARDED.to_numpy()
    stay = d.LOV.to_numpy()
    rows = []
    for age, cutoff in ((18, 240), (65, 180)):
        missed = (d.AGE.to_numpy() >= age) & (b > cutoff) & (stay <= 480)
        hour = missed & (b >= cutoff + 60)
        values = np.quantile(b[missed], [.25, .5, .75], method="inverted_cdf", weights=D.w[missed])
        row = dict(min_age=age, threshold=cutoff, missed=missed.sum(), hour=hour.sum(),
                   **interval("hour_pct", *D.ratio(hour, missed)))
        for q, value in zip((25, 50, 75), values):
            row[f"boarding_p{q}"] = value
            row[f"excess_p{q}"] = value - cutoff
        rows.append(row)
    save("missed_durations", rows)


def destination():
    rng = np.random.default_rng(20261230)
    nrep = 2000
    weights = np.empty((nrep, D.nps))
    for h, n in enumerate(D.n):
        multiplicity = rng.multinomial(n - 1, np.repeat(1 / n, n), nrep)
        weights[:, D.ps == h] = multiplicity * (n / (n - 1))

    def quantiles(values, mask, key):
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(values[idx], kind="stable")]
        cumulative = np.cumsum(D.w[idx])
        result = {}
        for q in (25, 50, 75, 90):
            result[f"{key}_p{q}"] = values[idx[np.searchsorted(cumulative, cumulative[-1] * (q / 100))]]
        draws = np.empty(nrep)
        for start in range(0, nrep, 128):
            batch = weights[start:start + 128, D.p[idx]] * D.w[idx]
            cdf = np.cumsum(batch, axis=1)
            if (cdf[:, -1] <= 0).any():
                raise ValueError("Empty replicate")
            pos = np.argmax(cdf >= cdf[:, [-1]] * .90, axis=1)
            draws[start:start + len(batch)] = values[idx[pos]]
        lo, hi = np.quantile(draws, [.025, .975], method="inverted_cdf")
        result.update({f"{key}_p90_lo": lo, f"{key}_p90_hi": hi})
        return result

    b, stay = d.BOARDED.to_numpy(), d.LOV.to_numpy()
    time_to_order = stay - b
    units = {"monitored": d.ADMIT.isin([1, 2]).to_numpy(),
             "other_bed": d.ADMIT.eq(6).to_numpy(), "critical_care": d.ADMIT.eq(1).to_numpy()}
    series = []
    for group, flag in units.items():
        for name, layer in (("paired", b >= 0), ("prolonged", b > 240), ("hour", b >= 300)):
            mask = flag & layer
            series.append(dict(group=group, subset=name, n=mask.sum(),
                               **quantiles(time_to_order, mask, "time_to_order"),
                               **quantiles(b, mask, "boarding")))
    save("destination_times", series)

    rates = []
    for key, domain, outcome in (("omission", b > 240, stay <= 480),
                                 ("uncounted", b >= 300, time_to_order <= 180)):
        contrasts = []
        for group in ("monitored", "other_bed"):
            den = units[group] & domain
            num = den & outcome
            total = D.w @ den
            p = (D.w @ num) / total
            residual = D.w * (num - p * den) / total
            contrasts.append((p, residual))
            rates.append(dict(group=group, outcome=key, n=den.sum(),
                              **interval("pct", *D.ratio(num, den))))
        (p, u), (q, v) = contrasts
        rates.append(dict(group="monitored_minus_other", outcome=key,
                          **interval("pct", 100 * (p - q), 100 * np.sqrt(D.var(u - v)))))
    save("destination_rates", rates)


if __name__ == "__main__":
    baseline()
    completeness()
    by_year()
    missed_durations()
    destination()
