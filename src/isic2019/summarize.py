"""Means, SDs and paired differences from the result files of pilot.py.

  python summarize.py results_natural.jsonl results_star.jsonl results_loso.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import t as tdist

KEY = {"natural": "within_site_macro_auc", "star": "withheld_auc", "chain": "withheld_auc",
       "loso": "within_site_macro_auc"}
REFS = ("erm", "sitenorm")


def paired(d, corrected):
    d = np.asarray(d, float)
    if len(d) < 2 or d.std() == 0:
        return float(d.mean()) if len(d) else np.nan, np.nan
    se = np.sqrt(d.var(ddof=1) * ((1 / len(d) + 0.3 / 0.7) if corrected else 1 / len(d)))
    return float(d.mean()), float(2 * tdist.sf(abs(d.mean()) / se, len(d) - 1))


for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]
    if not rows:
        continue
    exp = rows[0]["exp"]
    key = KEY[exp]
    print(f"\n=== {fn}  ({exp}; metric {key}, x100)")
    groups = defaultdict(list)
    for r in rows:
        groups[r["bridge"] if exp != "loso" else "all"].append(r)
    for b, g in groups.items():
        if exp == "star":
            print(f"-- bridge {'all' if b == -1 else b}")
        val = defaultdict(dict)
        extra = defaultdict(dict)
        for r in g:
            unit = (r["rep"], r.get("held_out_site", ""))
            if "not_estimable" in r:
                val[r["method"]] = None
                continue
            if r.get(key) is not None:
                val[r["method"]][unit] = 100 * r[key]
            if exp == "natural" and r.get("worst_site_macro_auc") is not None:
                extra[r["method"]][unit] = 100 * r["worst_site_macro_auc"]
            if "adabn" in r and r["adabn"].get(key) is not None:
                val[r["method"] + "+adabn"][unit] = 100 * r["adabn"][key]
        for m, v in val.items():
            if v is None:
                print(f"  {m:14s} not estimable")
                continue
            a = np.array(list(v.values()))
            line = f"  {m:14s} {a.mean():5.1f} ± {a.std(ddof=1) if len(a) > 1 else 0:4.1f} (n={len(a)})"
            if m in extra:
                w = np.array(list(extra[m].values()))
                line += f" | worst site {w.mean():5.1f}"
            for ref in REFS:
                if ref == m or not val.get(ref):
                    continue
                common = sorted(set(v) & set(val[ref]))
                d = [v[u] - val[ref][u] for u in common]
                if d:
                    md, p = paired(d, corrected=(exp != "loso"))
                    line += f" | vs {ref} {md:+5.1f} (p={p:.2g}, wins {sum(x > 0 for x in d)}/{len(d)})"
            print(line)
        if exp in ("star", "chain"):
            cells = defaultdict(lambda: defaultdict(list))
            for r in g:
                for c, a in (r.get("withheld") or {}).items():
                    cells[c][r["method"]].append(100 * a)
            if cells:
                ms = [m for m in val if val[m] is not None and "+adabn" not in m]
                print("  per withheld cell: " + " ".join(f"{m[:9]:>9s}" for m in ms))
                for c in sorted(cells):
                    print(f"  {c:18s} " + " ".join(
                        f"{np.mean(cells[c][m]):9.1f}" if cells[c][m] else f"{'-':>9s}" for m in ms))
