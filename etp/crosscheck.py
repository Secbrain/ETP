"""Cross-check per-seed transport outcomes from two output directories."""
from pathlib import Path
from .validate import check, read_results, index, equal


def verify_inputs(left, right):
    import json
    from .validate import check_records

    designs = []
    for folder in (left, right):
        check_records(folder, regenerate=True)
        designs.append(json.loads((folder / "design.json").read_text(encoding="utf8")))
    for key in ("settings", "points", "seeds"):
        check(designs[0][key] == designs[1][key], f"Mismatched {key}")
    return designs


def compare(left, right):
    verify_inputs(left, right)
    a, b = (index(read_results(root / "runs.csv")) for root in (left, right))
    check(
        a.keys() == b.keys() and len(a) > 0,
        "The designs have different point/seed keys or are empty",
    )
    for key, row in a.items():
        check(
            row.keys() == b[key].keys(),
            "Different output schemas. Use --paired for independent backends.",
        )
        fields = [k for k, v in row.items() if not equal(v, b[key][k])]
        check(not fields, f"{key} changed fields {fields}")
    return len(a)


def paired(left, right, destination):
    from .campaign import estimate, write_csv

    check(not destination.exists(), "Choose an unused output filename")
    designs = verify_inputs(left, right)
    a, b = (index(read_results(root / "runs.csv")) for root in (left, right))
    keys = {(p["key"], seed) for p in designs[0]["points"] for seed in designs[0]["seeds"]}
    check(a.keys() == b.keys() == keys, "Unmatched trial keys")
    rows = []
    for point in sorted({k[0] for k in keys}):
        pairs = [(a[point, s], b[point, s]) for s in designs[0]["seeds"]]
        check(all(x["trace_id"] == y["trace_id"] for x, y in pairs), "Unpaired requests")
        for metric in (
            "goodput",
            "raw_rate",
            "success",
            "conditional_success",
            "miss",
            "admission",
            "cost",
            "purif_cost",
            "jain",
            "recovery_ms",
        ):
            values = [
                (x[metric], y[metric]) for x, y in pairs if None not in (x[metric], y[metric])
            ]
            if values:
                n, m, h = estimate([y - x for x, y in values])
                rows.append(
                    dict(
                        point=point,
                        metric=metric,
                        n=n,
                        left=designs[0]["backend"],
                        right=designs[1]["backend"],
                        right_minus_left=m,
                        half_ci95=h,
                    )
                )
    write_csv(destination, rows)
    return len(rows)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--paired", type=Path, metavar="CSV", help="Summarize paired differences")
    args = p.parse_args()
    if args.paired:
        print("Paired comparisons", paired(args.left, args.right, args.paired))
    else:
        print("Matching runs", compare(args.left, args.right))
