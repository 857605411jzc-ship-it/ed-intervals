"""Time thresholds, paired differences and pointwise coverage estimates."""

import csv
import numpy as np


def write(name, data):
    with open(name + ".csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, data[0])
        writer.writeheader()
        writer.writerows(data)


def estimate(row, columns, metrics, design, patients):
    """Propagate uncertainty through functions of joint totals."""
    if design is None:
        from clinical import bootstrap
        values = bootstrap(patients, columns, metrics)
    else:
        matrix = np.asarray(columns, dtype=float)
        total = matrix @ design.w
        points = metrics(total)
        # Complex-step derivatives retain the covariance between ratios.
        derivatives = [
            metrics(total + 1e-20j * unit) for unit in np.eye(len(total))
        ]
        values = {}
        for name, value in points.items():
            gradient = np.array([d[name].imag * 1e20 for d in derivatives])
            se = np.sqrt(design.var((gradient @ matrix) * design.w))
            values[name] = value, value - 1.96 * se, value + 1.96 * se
    for name, interval in values.items():
        for suffix, value in zip(("", "_lo", "_hi"), interval):
            row[name + suffix] = value if name == "minutes" else 100 * value


def measures(z):
    n, e, l, m, r, h, g, gl, ulate, u, lu, x, any_u, cap_x, cap_u = z
    return dict(
        ev=e/n, ls=l/n, miss=m/e, revp=r/l, excess=l/e-1, fix=g/e,
        cond=g/h, lat=gl/g, minutes=u/e, latermin=lu/u, uncovered=u/x,
        any=any_u/e, extra4=cap_u/cap_x, early_late=ulate/e, miss_abs=m/n,
        rev_abs=r/n, both=(e-m)/n, neither=(n-l-m)/n,
    )


def difference(z):
    e3, e4, m3, m4, h3, h4, g3, g4, l3, l4 = z
    return dict(
        addedmiss=(m3-m4)/(e3-e4), dmiss=m3/e3-m4/e4,
        dfix=g3/e3-g4/e4, dcond=g3/h3-g4/h4, dlat=l3/g3-l4/g4,
    )


def coverage(z):
    e, h, g = z
    return dict(fix=g/e, cond=g/h, gone=1-h/e, seen=(h-g)/e)


def summarize(source, boarding, stay, age, design=None, patients=None):
    before = stay - boarding
    cohorts = [
        ("adult", age >= 18, 240),
        ("older", age >= 65, 180),
        ("older", age >= 65, 240),
    ]
    summary, minutes, older = [], [], []
    for group, eligible, cut in cohorts:
        e = eligible & (boarding > cut)
        l = eligible & (stay > 480)
        m = e & ~l
        h = eligible & (boarding >= cut + 60)
        x = np.maximum(boarding - cut, 0) * eligible
        u = np.minimum(x, np.maximum(480 - before - cut, 0))
        g = u >= 60
        assert np.array_equal(g, h & (before <= 420 - cut))
        cols = [eligible, e, l, m, l & ~e, h, g, g & l, (u > 0) & l, u,
                u * l, x, u > 0, np.minimum(x, 240), np.minimum(u, 240)]
        keys = "n e l m rev h g late laterx u ul x".split()
        info = dict(src=source, group=group, cut=cut)
        row = dict(info, **{k: int(v.sum()) for k, v in zip(keys, cols)})
        row.update(both_n=int((l & e).sum()), neither_n=int((eligible & ~e & ~l).sum()))
        estimate(row, cols, measures, design, patients)
        assert np.isclose(row["miss"] + row["early_late"], row["any"])
        summary.append(row)
        if group == "older":
            older.append([e, m, h, g, g & l])
            if cut == 240:
                continue
        grid = range(1, 181) if group == "adult" else (1, 15, 30, 60, 90, 120, 180)
        # Batch patient-level contributions to use the same draws at all times.
        risk = [(x >= t, u >= t) for t in grid]
        if design is None:
            from clinical import cluster_totals
            sums = cluster_totals(patients, [e] + [v for pair in risk for v in pair])
        for j, (t, (at_risk, gap)) in enumerate(zip(grid, risk)):
            point = dict(info, t=t, e=row["e"], h=int(at_risk.sum()), g=int(gap.sum()))
            if design is None:
                values = coverage((sums[0], sums[2*j+1], sums[2*j+2]))
                for key, v in values.items():
                    point[key] = 100 * v[0]
                    point[key+"_lo"], point[key+"_hi"] = 100 * np.quantile(v[1:], [.025, .975])
            else:
                estimate(point, [e, at_risk, gap], coverage, design, None)
            assert np.isclose(point["fix"] + point["gone"] + point["seen"], 100)
            if t == 60:
                assert np.isclose(point["cond"], row["cond"])
            minutes.append(point)
    paired = [v for pair in zip(*older) for v in pair]
    extra = dict(src=source, added=int((paired[0] & ~paired[1]).sum()),
                 more_m=int((paired[2] & ~paired[3]).sum()))
    estimate(extra, paired, difference, design, patients)
    return summary, minutes, extra
