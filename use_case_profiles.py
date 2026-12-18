"""Limitation and RTFP profiles by stated primary use case (Supplementary Table 19).

Groups the 37 articles by the stated primary use case recorded in
studies_extraction_37.csv and summarizes, per group: high-severity counts
(rating 3) on L3, L4, and L5; C2 and C3 at level 2 (implemented) or 3
(empirically evaluated); and C4 and C10 at level 1 (discussed) or higher.
Percentages use one decimal, rounded half up, as in the manuscript.
"""

import csv
from decimal import Decimal, ROUND_HALF_UP

GROUPS = [
    "Clinical or health monitoring",
    "General affective computing",
    "Stress/workload monitoring",
    "Automotive/safety",
    "Consumer HCI",
]


def pct(num, den):
    return str((Decimal(100 * num) / Decimal(den)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main():
    with open("studies_extraction_37.csv", encoding="utf-8-sig") as f:
        ext = {r["#"]: r for r in csv.DictReader(f)}
    with open("figures/limitations_37.csv", encoding="utf-8-sig") as f:
        lim = {r["#"]: r for r in csv.DictReader(f)}
    with open("figures/rtfp_fourlevel_37.csv", encoding="utf-8-sig") as f:
        rtfp = {r["#"]: r for r in csv.DictReader(f)}

    members = {g: [s for s in ext if ext[s]["Stated Primary Use Case"] == g] for g in GROUPS}
    assert sum(len(v) for v in members.values()) == 37

    def high(sids, L):
        return sum(1 for s in sids if lim[s][L] == "3")

    def at_least(sids, C, th):
        return sum(1 for s in sids if rtfp[s][C].strip().isdigit() and int(rtfp[s][C]) >= th)

    lines = ["Limitation and RTFP profiles by stated primary use case (Supplementary Table 19)", "",
             "Use case | n | L3 high | L4 high | L5 high | C2>=2 | C3>=2 | C4>=1 | C10>=1"]
    totals = [0] * 8
    for g in GROUPS:
        s = members[g]
        row = [len(s), high(s, "L3"), high(s, "L4"), high(s, "L5"),
               at_least(s, "C2", 2), at_least(s, "C3", 2), at_least(s, "C4", 1), at_least(s, "C10", 1)]
        totals = [a + b for a, b in zip(totals, row)]
        lines.append(g + " | " + " | ".join(str(v) for v in row))
    lines.append("Total | " + " | ".join(str(v) for v in totals))

    # Cross-checks against the counts reported in the manuscript
    assert totals == [37, 31, 16, 26, 3, 20, 1, 0]

    clin = members["Clinical or health monitoring"]
    rest = [s for g in GROUPS[1:] for s in members[g]]
    lines += ["",
              "Clinical or health monitoring (n = 21): "
              f"L3 high {high(clin, 'L3')} ({pct(high(clin, 'L3'), 21)}%), "
              f"L4 high {high(clin, 'L4')} ({pct(high(clin, 'L4'), 21)}%), "
              f"L5 high {high(clin, 'L5')} ({pct(high(clin, 'L5'), 21)}%)",
              "Remaining studies (n = 16): "
              f"L3 high {high(rest, 'L3')} ({pct(high(rest, 'L3'), 16)}%), "
              f"L4 high {high(rest, 'L4')} ({pct(high(rest, 'L4'), 16)}%), "
              f"L5 high {high(rest, 'L5')} ({pct(high(rest, 'L5'), 16)}%)"]

    out = "\n".join(lines) + "\n"
    print(out)
    with open("use_case_profiles_results.txt", "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
