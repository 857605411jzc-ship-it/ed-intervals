"""Count-matched cutoffs with resampling of selection and evaluation."""

import numpy as np


def calibrate(source, stay, boarding, design=None, years=None, patients=None):
    clinical = design is None
    if clinical:
        ids, member = np.unique(patients, return_inverse=True)
        order = np.random.default_rng(20261229).permutation(len(ids))
        train_ids, test_ids = np.split(order, [int(.7 * len(ids))])
        training = np.isin(member, train_ids)
        base = np.ones(len(stay))
    else:
        training = years < 2022
        base = design.w
        strata = [np.flatnonzero(design.ps == i) for i in range(len(design.n))]
    event = boarding > 240
    index = np.clip(stay.astype(int) - 240, 0, 601)

    def evaluate(weights, train, test):
        bins = np.bincount(index[train], weights=weights[train], minlength=602)
        target = weights[event & train].sum()
        listed = np.cumsum(bins[::-1])[::-1][1:]
        cutoff = 240 + np.argmin(abs(listed - target))
        cases = test & event
        denominator = weights[cases].sum()
        diff = weights[test & (stay > cutoff)].sum() - denominator
        miss = weights[cases & (stay <= cutoff)].sum() / denominator
        fixed = weights[cases & (stay <= 480)].sum() / denominator
        return [cutoff, miss, diff / denominator, diff / weights[test].sum(),
                fixed, miss - fixed]

    rng = np.random.default_rng(20261230)
    all_visits = np.ones_like(training)
    samples = [("full", all_visits, all_visits), ("holdout", training, ~training)]
    draws = np.empty((2, 2000, 6))
    for i in range(draws.shape[1]):
        if clinical:
            counts = np.zeros(len(ids))
            for group in (train_ids, test_ids):
                counts += np.bincount(rng.choice(group, len(group)), minlength=len(ids))
            weights = counts[member]
        else:
            multipliers = np.zeros(design.nps)
            for units in strata:
                n = len(units)
                counts = np.bincount(rng.integers(0, n, n-1), minlength=n)
                multipliers[units] = counts * n / (n-1)
            weights = base * multipliers[design.p]
        for j, (_, train, test) in enumerate(samples):
            draws[j, i] = evaluate(weights, train, test)

    rows = []
    for j, (label, train, test) in enumerate(samples):
        observed = evaluate(base, train, test)
        cutoff = observed[0]
        row = dict(src=source, case=label, train=train.sum(), test=test.sum(),
                   events=(event & test).sum(), listed=((stay > cutoff) & test).sum(),
                   missed=(event & (stay <= cutoff) & test).sum())
        for q, key in enumerate(("c", "miss", "load", "gap", "fixed", "delta")):
            lo, hi = np.quantile(draws[j, :, q], [.025, .975], method="inverted_cdf")
            scale = 1 if key == "c" else 100
            row[key] = scale * observed[q]
            row[key + "_lo"] = scale * lo
            row[key + "_hi"] = scale * hi
        rows.append(row)
    return rows


def fixed_rule(national):
    """Apply a training cutoff to the survey test year with fixed-cutoff intervals."""
    frame = national.d
    stay = frame.LOV.to_numpy()
    boarding = frame.BOARDED.to_numpy()
    weights = national.D.w
    event = boarding > 240
    holdout = frame.year.to_numpy() == 2022
    population = national.a.loc[national.a.year == 2022]
    test_design = national.Design(population).subset(frame.index[holdout])
    rows = []
    for positive in (False, True):
        keep = boarding > 0 if positive else boarding >= 0
        train = keep & ~holdout
        target = weights[event & train].sum()
        chosen = min(range(240, 841), key=lambda t: abs(weights[train & (stay > t)].sum() - target))
        for cutoff in (480, chosen):
            test = keep & holdout
            listed = test & (stay > cutoff)
            cases = event & test
            missed = cases & ~listed
            row = dict(positive_only=positive, train=train.sum(), test=test.sum(),
                       c=cutoff, events=cases.sum(), listed=listed.sum(), missed=missed.sum())
            for key, num in (("miss", missed), ("load", listed)):
                pct, se = test_design.ratio(num[holdout], cases[holdout])
                if key == "load":
                    pct -= 100
                row[key] = pct
                row[key + "_lo"] = pct - 1.96 * se
                row[key + "_hi"] = pct + 1.96 * se
            rows.append(row)
    return rows
