"""Cross-check all selected designs against the archived candidate tables."""

from math import isclose
from openpyxl import load_workbook
from verify import selected, R, p

book = load_workbook(p.parent / "JES_Results.xlsx", read_only=True, data_only=True)
seen = set()
for row in book["Selected designs"].iter_rows(min_row=2, values_only=True):
    site, context, limit, arch, rule, *values = row
    cap = 1 if limit == "None" else float(limit)
    key = (site, context, cap)
    if key in seen:
        raise ValueError(f"Duplicate {key}")
    seen.add(key)
    r = selected[key]
    base = R[site, cap]
    expected_rule = {
        0: "Parked only",
        1: "Immediate",
        8: "75% threshold",
        11: "Deadline",
    }[int(r["policy"])]
    if (r["arch"], expected_rule) != (arch, rule):
        raise ValueError(key)
    cost = float(r["costU"])
    expected = [
        r["B"],
        base["Bstat"],
        0.9 * float(r["emp"]) + 0.1 * float(r["long"]),
        r["U"],
        r["long"],
        r["longU"],
        cost,
        base["Cstat"],
        1 - cost / float(base["Cstat"]),
        1 - cost / float(base["Ccont"]),
        r["longEENS"],
        r["longEID"],
    ]
    for col, (actual, target) in enumerate(zip(values, expected, strict=True), 6):
        if not isclose(actual, float(target), abs_tol=1e-8, rel_tol=1e-9):
            raise ValueError((key, col, actual, target))
if seen != set(selected):
    raise ValueError("Missing design")
print(f"Workbook verified: {len(seen)} rows")
