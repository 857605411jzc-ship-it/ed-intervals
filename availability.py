"""Weighted sensitivity analyses for incomplete or zero boarding times."""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t

from national import a, full, x


design = full.subset(x.index)
paired = x.ok.to_numpy()
boarding = x.BOARDED.to_numpy()
stay = x.LOV.to_numpy()


def predictors(augmented):
    sites = ["year", "HOSPCODE"]
    grouped = a.assign(positive=a.EDWT.clip(lower=0)).groupby(sites)
    volume = grouped.PATWT.transform("sum") / grouped.positive.transform("sum")
    volume = volume.reindex(x.index)
    reason = x.RFV1

    # Omit the first category of each variable as the reference.
    categories = {
        "year": x.year,
        "region": x.REGION,
        "metro": x.MSA == 1,
        "residency": np.select([x.EMEDRES == 2, x.EMEDRES == 1], [0, 1], 2),
        "reported_boarding": np.select([x.BOARD == 2, x.BOARD == 1], [0, 1], 2),
        "volume": np.select([volume <= 25000, volume <= 50000, volume <= 75000], [2, 0, 1], 3),
        "age": np.digitize(x.AGE, [45, 65, 75]),
        "sex": x.SEX,
        "ambulance": np.select([x.ARREMS == 1, x.ARREMS == 2], [0, 2], 1),
        "urgency": np.select([x.IMMEDR.isin([1, 2]), x.IMMEDR.between(3, 5)], [0, 1], 2),
        "reason": np.select(
            [reason.between(10000, 10999), reason.between(11000, 13999),
             reason.between(14000, 14999), reason.between(15000, 16399),
             reason.between(16400, 19999), reason.between(50000, 59999)],
            [0, 6, 3, 5, 2, 4], 1
        ),
        "destination": np.select(
            [x.ADMIT.isin([1, 2]), x.ADMIT.between(3, 5), x.ADMIT == 6], [3, 1, 0], 2
        ),
        "arrival": np.select(
            [x.ARRTIME.between(0, 759), x.ARRTIME.between(800, 1559),
             x.ARRTIME.between(1600, 2359)], [0, 1, 2], 3
        ),
        "wait": np.select(
            [x.WAITTIME.between(0, 15), x.WAITTIME.between(16, 30), x.WAITTIME > 30],
            [2, 0, 1], 3
        ),
        "payer": x.PAYTYPER.clip(lower=0),
    }
    matrix = pd.get_dummies(pd.DataFrame(categories).astype(str), drop_first=True, dtype=float)
    continuous = [np.log(design.w)]
    if augmented:
        code = x.groupby(sites).ok
        rate = (code.transform("sum") - paired + 5 * paired.mean()) / (code.transform("size") + 4)
        continuous.append(rate.to_numpy())
    z = np.column_stack(continuous)
    return np.column_stack([np.ones(len(x)), matrix.to_numpy(), (z - z.mean(0)) / z.std(0)])


def fit(matrix, target, weight, ridge=1):
    penalty = np.eye(matrix.shape[1]) * ridge
    penalty[0, 0] = 0
    theta = np.zeros(len(penalty))
    for _ in range(80):
        p = expit(matrix @ theta)
        hessian = (matrix.T * (weight * p * (1 - p))) @ matrix + penalty
        gradient = (weight * (target - p)) @ matrix - penalty @ theta
        step = np.linalg.solve(hessian, gradient)
        theta += step
        if np.max(np.abs(step)) < 1e-8:
            return theta, expit(matrix @ theta), np.linalg.inv(hessian)
    raise ArithmeticError("Logistic regression did not converge")


def ipw(augmented):
    matrix = predictors(augmented)
    base = design.w / design.w.mean()
    _, p, inverse = fit(matrix, paired, base)
    event = paired & (boarding > 240)
    missed = event & (stay <= 480)
    w = design.w / p.clip(.05, .95)
    total = w[event].sum()
    point = (w @ missed) / total

    # Joint linearization of the ratio and the fitted probability of a valid pair.
    residual = w * (missed - point * event)
    gradient = (-residual * (1 - p) * ((p > .05) & (p < .95))) @ matrix
    adjustment = (matrix @ (inverse @ gradient)) * (paired - p) * base
    se = np.sqrt(design.var((residual + adjustment) / total))
    return dict(augmented=augmented, effective_n=total**2 / (w[event] @ w[event]),
                pct=100 * point, lo=100 * (point - 1.96 * se), hi=100 * (point + 1.96 * se))


def scores(matrix, outcome, included, ridge=1):
    weight = design.w / design.w[included].mean() * included
    theta, p, inverse = fit(matrix, outcome, weight, ridge)
    influence = (matrix @ inverse) * ((outcome - p) * weight)[:, None]
    units = np.stack([design.residuals(column) for column in influence.T], axis=1)
    return theta, units


def impute(augmented=False, zeros="retain", draws=100):
    matrix = predictors(augmented)
    known_stay = stay >= 0
    known_b = (boarding >= 0) & (~known_stay | (boarding <= stay))
    if zeros == "all_unknown":
        known_b &= boarding != 0
    elif zeros == "long_stay_unknown":
        known_b &= ~((boarding == 0) & (stay > 480))

    # The last model estimates long stay when only boarding of 241 to 480 minutes is known.
    event = boarding > 240
    long_stay = stay > 480
    models = [
        scores(matrix, stay > 240, known_stay),
        scores(matrix, long_stay, known_stay & (stay > 240)),
        scores(np.column_stack([matrix, long_stay]), event, known_stay & known_b & (stay > 240)),
        scores(matrix, long_stay, known_stay & known_b & event & (boarding <= 480), ridge=2),
    ]
    missing = ~known_stay | ~known_b
    available_b = known_b[missing]
    observed = stay[missing]
    duration = boarding[missing]
    features = matrix[missing]
    rng = np.random.default_rng(20261229)
    odds = (1.,) if augmented or zeros != "retain" else (1., 2., .5)
    records = {factor: [] for factor in odds}
    complete = event & ~missing
    complete_missed = complete & ~long_stay

    # Shared PSU multipliers preserve covariance between fitted models.
    for multiplier in rng.normal(size=(draws, design.nps)):
        coef = [theta + multiplier @ influence for theta, influence in models]
        random = rng.random((3, len(features)))
        p4 = expit(features @ coef[0])
        p8 = expit(features @ coef[1])
        above4 = np.where(observed >= 0, observed > 240, random[0] < p4)
        above8 = above4 & np.where(observed >= 0, observed > 480, random[1] < p8)
        conditional = expit(features @ coef[3])
        above8[available_b] = ((duration > 480) | (random[1] < conditional))[available_b]
        linear = features @ coef[2][:-1]
        for factor in odds:
            shift = np.log(factor)
            probability = expit(np.where(above8, linear + coef[2][-1] - shift, linear + shift))
            new = np.where(available_b, duration > 240, above4 & (random[2] < probability))
            events, missed = complete.copy(), complete_missed.copy()
            events[missing] = new
            missed[missing] = new & ~above8
            point, se = design.ratio(missed, events)
            records[factor].append((point, se**2))

    for factor, results in records.items():
        estimates, variances = np.array(results).T
        mean = estimates.mean()
        within = variances.mean()
        between = estimates.var(ddof=1)
        variance = within + (1 + 1 / draws) * between
        fraction = (1 + 1 / draws) * between / variance
        # Barnard-Rubin degrees of freedom.
        old = (draws - 1) / fraction**2
        observed_df = design.df * (design.df + 1) / (design.df + 3) * (1 - fraction)
        df = 1 / (1 / old + 1 / observed_df)
        width = t.ppf(.975, df) * np.sqrt(variance)
        yield dict(augmented=augmented, zeros=zeros, odds=factor, imputed=missing.sum(),
                   pct=mean, lo=mean - width, hi=mean + width, within=within,
                   between=between, df=df, mcse=np.sqrt(between / draws))


if __name__ == "__main__":
    pd.DataFrame([ipw(False), ipw(True)]).to_csv("survey_ipw.csv", index=False)
    scenarios = [(False, "retain"), (True, "retain"),
                 (False, "long_stay_unknown"), (False, "all_unknown")]
    rows = [row for args in scenarios for row in impute(*args)]
    pd.DataFrame(rows).to_csv("survey_imputation.csv", index=False)

