#!/usr/bin/env python3
"""OntoPharm-RWE: proof-of-concept pipeline (pull, repair, map, count, score, rank).

Data   : openFDA drug adverse-event endpoint (https://api.fda.gov/drug/event.json)
Needs  : Python 3.8+ and the standard library only (no GPU, no extra packages)
Run    : python ontopharm_rwe.py            (writes results/ in the current folder)
Licence: Apache-2.0

Note: the paper reports illustrative sample values from a proof-of-concept
simulation. Re-running on live openFDA data will give different numbers.
"""
import csv
import json
import math
import os
import random
import time
import urllib.request
from collections import defaultdict
from datetime import date

N_REPORTS = 500          # number of 2024 reports to pull
MIN_SUPPORT = 3          # an edge needs >= 3 supporting reports
LAMBDA = 0.1             # decay rate per week
B = 100                  # bootstrap resamples
PRR_CUT = 2.0            # stability threshold on PRR
TOP_K = 20
URL = ("https://api.fda.gov/drug/event.json?"
       "search=receivedate:[20240101+TO+20241231]&limit=%d" % N_REPORTS)


def pull(url=URL):
    """Stage 1: download reports (JSON over HTTPS, no key needed at this volume)."""
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)["results"]


def to_week(yyyymmdd):
    d = date(int(yyyymmdd[:4]), int(yyyymmdd[4:6]), int(yyyymmdd[6:8]))
    return (d - date(2024, 1, 1)).days // 7


def parse(results):
    """Stage 2-3: map each report to harmonised generic drug names and MedDRA terms."""
    reports = []
    for r in results:
        pat = r.get("patient", {})
        drugs = set()
        for d in pat.get("drug", []):
            names = d.get("openfda", {}).get("generic_name", [])
            if names:
                drugs.add(names[0].strip().lower())
        events = {e["reactionmeddrapt"].strip().lower()
                  for e in pat.get("reaction", []) if "reactionmeddrapt" in e}
        if drugs and events:
            reports.append({"drugs": drugs, "events": events,
                            "week": to_week(r.get("receivedate", "20240101"))})
    return reports


def repair(weekly):
    """Linear interpolation of empty weekly bins, equation (1) of the paper."""
    out = dict(weekly)
    for t in range(max(weekly) + 1):
        if weekly.get(t, 0) == 0:
            lo = max((k for k in weekly if k < t and weekly[k] > 0), default=None)
            hi = min((k for k in weekly if k > t and weekly[k] > 0), default=None)
            if lo is not None and hi is not None:
                out[t] = weekly[lo] + (t - lo) / (hi - lo) * (weekly[hi] - weekly[lo])
    return out


def prr(a, b, c, d):
    """Smoothed proportional reporting ratio, equation (3)."""
    return ((a + 0.5) / (a + b + 1)) / ((c + 0.5) / (c + d + 1))


def count(reports, min_support=MIN_SUPPORT):
    """Stage 4: contingency counts and report lists for every retained pair."""
    pair_reports = defaultdict(list)
    for i, r in enumerate(reports):
        for dr in r["drugs"]:
            for ev in r["events"]:
                pair_reports[(dr, ev)].append(i)
    return {p: ids for p, ids in pair_reports.items() if len(ids) >= min_support}


def tables(reports, pairs, weights=None):
    """Return {pair: (a, b, c, d)} using optional resampling weights per report."""
    w = weights or [1] * len(reports)
    n = sum(w)
    n_drug, n_event = defaultdict(int), defaultdict(int)
    for wi, r in zip(w, reports):
        if wi:
            for dr in r["drugs"]:
                n_drug[dr] += wi
            for ev in r["events"]:
                n_event[ev] += wi
    out = {}
    for (dr, ev), ids in pairs.items():
        a = sum(w[i] for i in ids)
        b, c = n_drug[dr] - a, n_event[ev] - a
        out[(dr, ev)] = (a, b, c, n - a - b - c)
    return out


def score(reports, pairs, seed=1):
    """Stage 5: PRR, decay rho, bootstrap stability s and fused score Phi."""
    rng = random.Random(seed)
    now = max(r["week"] for r in reports)
    base = tables(reports, pairs)
    stable = {p: 0 for p in pairs}
    for _ in range(B):
        draw = [0] * len(reports)
        for _ in reports:
            draw[rng.randrange(len(reports))] += 1
        for p, (a, b, c, d) in tables(reports, pairs, draw).items():
            if a > 0 and prr(a, b, c, d) >= PRR_CUT:
                stable[p] += 1
    rows = []
    for p, ids in pairs.items():
        a, b, c, d = base[p]
        ratio = prr(a, b, c, d)
        rho = sum(math.exp(-LAMBDA * (now - reports[i]["week"])) for i in ids) / len(ids)
        s = stable[p] / B
        omega = 1.0      # indication lookup is simulated in the paper; fixed to 1 here
        phi = omega * s * (1 + rho) / 2 * math.log2(ratio) if ratio > 1 else 0.0
        rows.append({"drug": p[0], "event": p[1], "a": a, "prr": round(ratio, 3),
                     "rho": round(rho, 3), "s": round(s, 3), "phi": round(phi, 3)})
    return sorted(rows, key=lambda r: -r["phi"])


def export(rows, reports, outdir="results"):
    """Stage 6: top-K node-link scene plus 12 per-stage edge lists for Figure 7."""
    os.makedirs(outdir, exist_ok=True)
    top = rows[:TOP_K]
    nodes = sorted({r["drug"] for r in top} | {r["event"] for r in top})
    with open(os.path.join(outdir, "top20_scene.json"), "w") as f:
        json.dump({"nodes": [{"id": n} for n in nodes],
                   "links": [{"source": r["drug"], "target": r["event"], "phi": r["phi"]}
                             for r in top]}, f, indent=2)
    with open(os.path.join(outdir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for k in range(1, 13):                       # stages A..L, 4-week increments
        sub = [r for r in reports if r["week"] < 4 * k]
        edges = count(sub)
        with open(os.path.join(outdir, "supp_stage_%02d.csv" % k), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["drug", "event", "reports"])
            for (dr, ev), ids in edges.items():
                w.writerow([dr, ev, len(ids)])


def main():
    t0 = time.time()
    reports = parse(pull())
    weekly = defaultdict(int)
    for r in reports:
        weekly[r["week"]] += 1
    filled = repair(weekly)
    pairs = count(reports)
    rows = score(reports, pairs)
    export(rows, reports)
    nodes = {d for d, _ in pairs} | {e for _, e in pairs}
    print("reports used      :", len(reports))
    print("weekly bins filled:", len(filled) - len(weekly))
    print("nodes / edges     :", len(nodes), "/", len(pairs))
    print("top pair          :", rows[0] if rows else None)
    print("wall-clock (s)    : %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
