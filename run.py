"""Compute visit-level classifications and save aggregate summaries."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

for backend in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[backend] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nhamcs", type=Path, help="Directory of ED ZIP files")
    parser.add_argument("--mcmed", type=Path, help="Directory of visits.csv and orders.csv")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not args.nhamcs and not args.mcmed:
        parser.error("Specify at least one data source.")
    for value, key in [(args.nhamcs, "NHAMCS_DIR"), (args.mcmed, "MCMED_DIR")]:
        if value:
            if not value.is_dir():
                parser.error(f"Missing input directory: {value}")
            os.environ[key] = str(value.resolve())
    directory = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.out)

    def run(module):
        subprocess.run([sys.executable, "-B", str(directory / (module + ".py"))], check=True)

    from calibration import calibrate, fixed_rule
    from intervals import summarize, write

    tables, times, changes, cutoffs = [], [], [], []

    def analyze(source, b, t, age, design=None, years=None, patients=None):
        print(source, flush=True)
        rows, curve, change = summarize(source, b, t, age, design, patients)
        tables.extend(rows)
        times.extend(curve)
        changes.append(change)
        cutoffs.extend(calibrate(source, t, b, design, years, patients))

    if args.nhamcs:
        import national as n
        analyze("NHAMCS", n.d.BOARDED.to_numpy(), n.d.LOV.to_numpy(),
                n.d.AGE.to_numpy(), design=n.D, years=n.d.year.to_numpy())
        write("fixed_cutoffs", fixed_rule(n))
        run("survey")
        run("availability")
    if args.mcmed:
        import clinical as c
        mask = c.full
        b = (c.d[mask] - c.f[mask]) / c.k
        t = (c.d[mask] - c.a[mask]) / c.k
        assert (b % 1 == 0).all() and (t % 1 == 0).all()
        assert (c.age[mask] >= 18).all()
        analyze("Stanford", b, t, c.age[mask], patients=c.person[mask])
        run("clocks")
    write("overall", tables)
    write("minutes", times)
    write("older_difference", changes)
    write("calibration", cutoffs)
    if args.nhamcs and args.mcmed:
        run("groups")
        run("plots")


if __name__ == "__main__":
    main()
