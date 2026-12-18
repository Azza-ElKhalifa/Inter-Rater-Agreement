"""Scoring-threshold sensitivity analysis (Supplementary Table 18).

Panel A: shifts the L1 sample-size bands to two alternative sets and
recomputes the L1 severity distribution from the largest analyzed cohort
per article (sample_sizes_37.csv).

Panel B: recomputes the prevalence of each limitation criterion (L1-L6)
with high severity defined as a rating of 3 (primary) and alternatively
as a rating of 2 or 3 (figures/limitations_37.csv).
"""

import csv

BAND_SETS = [
    ("Primary: <20 / 20-49 / >=50", 20, 50),
    ("Alternative 1: <15 / 15-39 / >=40", 15, 40),
    ("Alternative 2: <30 / 30-99 / >=100", 30, 100),
]

CRITERIA = {
    "L1": "Sample-size exposure",
    "L2": "Population diversity",
    "L3": "Ecological validity",
    "L4": "Validation strategy",
    "L5": "Dataset generalizability",
    "L6": "Construct and reference-standard validity",
}


def main():
    with open("sample_sizes_37.csv", encoding="utf-8-sig") as f:
        sizes = {r["#"]: r for r in csv.DictReader(f)}
    with open("figures/limitations_37.csv", encoding="utf-8-sig") as f:
        ratings = {r["#"]: r for r in csv.DictReader(f)}

    assert len(sizes) == len(ratings) == 37
    for sid in sizes:
        assert sizes[sid]["Study"] == ratings[sid]["Study"], sid

    lines = ["Scoring-threshold sensitivity analysis (Supplementary Table 18)", ""]

    # Panel A: L1 band sensitivity
    lines += ["Panel A: L1 sample-size band sensitivity",
              "Largest analyzed cohort per article; one article Unclear (excluded, n = 36)", ""]
    established = {sid: int(r["Largest_Analyzed_N"]) for sid, r in sizes.items()
                   if r["Largest_Analyzed_N"] != "Unclear"}
    assert len(established) == 36

    for label, hi_cut, lo_cut in BAND_SETS:
        high = sum(1 for n in established.values() if n < hi_cut)
        low = sum(1 for n in established.values() if n >= lo_cut)
        moderate = len(established) - high - low
        lines.append(f"{label}: high {high}, moderate {moderate}, low {low}")

    # Cross-check: primary bands must reproduce the published L1 ratings
    band = {3: lambda n: n < 20, 2: lambda n: 20 <= n < 50, 1: lambda n: n >= 50}
    for sid, n in established.items():
        l1 = int(ratings[sid]["L1"])
        assert band[l1](n), (sid, n, l1)
    lines += ["Cross-check: primary bands reproduce the published L1 ratings for all 36 rated articles", ""]

    # Panel B: high-severity definition sensitivity
    lines += ["Panel B: high-severity definition sensitivity",
              "Prevalence per criterion; denominators 37 studies (36 for L1)", ""]
    for crit, name in CRITERIA.items():
        vals = [int(r[crit]) for r in ratings.values() if r[crit].strip().isdigit()]
        denom = len(vals)
        n3 = sum(1 for v in vals if v == 3)
        n23 = sum(1 for v in vals if v >= 2)
        lines.append(f"{crit} {name}: rating=3 {n3}/{denom} ({100*n3/denom:.1f}%), "
                     f"rating>=2 {n23}/{denom} ({100*n23/denom:.1f}%)")

    out = "\n".join(lines) + "\n"
    print(out)
    with open("threshold_sensitivity_results.txt", "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
