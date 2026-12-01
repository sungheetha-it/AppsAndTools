#!/usr/bin/env python3
"""MarineKG-Search: reference implementation (OBIS -> graded RDF graph -> ranked evidence).

Usage:
    pip install pandas numpy requests rdflib
    python marinekg_search.py                      # live OBIS feed, Arabian Sea polygon
    python marinekg_search.py --offline            # synthetic records (no network)
    python marinekg_search.py --query "Thunnus albacares"

Data source: https://api.obis.org/v3/occurrence  (portal: https://obis.org/data/access/)
Licence    : Apache-2.0 (code). OBIS records keep their own licences.
Note       : taxonomy ranks (species -> genus -> family -> order) stand in for the ontology
             hops; ENVO/WoRMS alignment can replace RANKS without changing the core.
"""
import argparse
import numpy as np
import pandas as pd
import requests
from rdflib import Graph, Literal, Namespace, RDF

OBIS = "https://api.obis.org/v3/occurrence"
POLY = "POLYGON((68 5,78 5,78 20,68 20,68 5))"      # Arabian Sea, 68-78E, 5-20N
EX = Namespace("http://example.org/marinekg#")
RANKS = ["scientificName", "genus", "family", "order"]
GAMMA = {"C": 1.0, "P": 0.7, "S": 0.4}
ALPHA, LAMBDA, K = 0.6, 0.7, 3
COLS = RANKS + ["class", "decimalLongitude", "decimalLatitude", "eventDate", "depth"]


def fetch(calls=5, size=1000):
    """Page through the live OBIS API (5 x 1,000 rows by default)."""
    frames, after = [], None
    for _ in range(calls):
        params = {"geometry": POLY, "size": size}
        if after:
            params["after"] = after
        res = requests.get(OBIS, params=params, timeout=60).json()["results"]
        frames.append(pd.DataFrame(res))
        after = res[-1]["id"]
    df = pd.concat(frames, ignore_index=True)
    return df.reindex(columns=COLS).dropna(subset=["scientificName"]).reset_index(drop=True)


def synthetic(n=5000, seed=42):
    """Offline stand-in with the same columns (for testing the pipeline only)."""
    rng = np.random.default_rng(seed)
    sp = [f"Genus{g:03d} species{s}" for g in range(120) for s in range(4)][:412]
    pick = rng.zipf(1.6, n) % len(sp)
    df = pd.DataFrame({"scientificName": [sp[i] for i in pick]})
    gi = df.scientificName.str.extract(r"Genus(\d+)")[0].astype(int)
    df["genus"], df["family"], df["order"] = "G" + gi.astype(str), "F" + (gi // 4).astype(str), "O" + (gi // 12).astype(str)
    df["class"] = np.where(gi < 60, "Actinopterygii", "Malacostraca")
    df["decimalLongitude"] = rng.uniform(68, 78, n)
    df["decimalLatitude"] = rng.uniform(5, 20, n)
    df["eventDate"] = np.where(rng.random(n) < 0.80, "2015-06-01", None)
    df["depth"] = np.where(rng.random(n) < 0.80, rng.uniform(0, 200, n), np.nan)
    return df


# ---- CORE (15 lines): grade -> expand -> score -------------------------------
def core(df, query, alpha=ALPHA, lam=LAMBDA, k=K):
    miss = df[["scientificName", "eventDate", "depth"]].isna().sum(axis=1)
    miss = miss + df[["decimalLongitude", "decimalLatitude"]].isna().any(axis=1)
    df = df.assign(grade=np.select([miss == 0, miss == 1], ["C", "P"], "S"))
    q = df[df.scientificName == query].iloc[0]
    hop = pd.Series(np.inf, index=df.index)
    for h in range(k, -1, -1):
        hop[df[RANKS[h]] == q[RANKS[h]]] = h
    tok = lambda s: set(str(s).lower().split())
    jac = lambda s: len(tok(s) & tok(query)) / len(tok(s) | tok(query))
    sim, phi = df.scientificName.map(jac), lam ** hop
    df["score"] = alpha * sim + (1 - alpha) * df.grade.map(GAMMA) * phi
    df["cell"] = df.decimalLongitude.floordiv(1).astype(str) + "_" + df.decimalLatitude.floordiv(1).astype(str)
    df["rank"] = df.score.rank(ascending=False, method="first").astype(int)
    return df.sort_values("rank")
# ---- END CORE ----------------------------------------------------------------


def build_graph(df):
    """RDF graph: occurrence -> taxon, class, grid cell, grade, depth band."""
    g = Graph()
    for i, r in df.iterrows():
        o = EX[f"occ{i}"]
        g.add((o, RDF.type, EX[str(r["class"]).replace(" ", "_")]))
        g.add((o, EX.taxon, Literal(r.scientificName)))
        g.add((o, EX.cell, Literal(r.cell)))
        g.add((o, EX.grade, Literal(r.grade)))
        g.add((o, EX.depthBand, Literal("unknown" if pd.isna(r.depth) else f"{int(r.depth // 50) * 50}m")))
    return g


def hotspots(df, max_suspected=0.25):
    """Richness z-score per cell; alerts only for cells that pass the grade gate."""
    cells = df.groupby("cell").agg(n=("scientificName", "nunique"), s=("grade", lambda x: (x == "S").mean()))
    cells["z"] = (cells.n - cells.n.mean()) / cells.n.std(ddof=0)
    cells["alert"] = (cells.z >= 2.0) & (cells.s <= max_suspected)
    return cells.sort_values("z", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use synthetic records")
    ap.add_argument("--query", default=None, help="scientific name to search")
    a = ap.parse_args()
    df = synthetic() if a.offline else fetch()
    query = a.query or df.scientificName.value_counts().index[0]
    ranked = core(df, query)
    g = build_graph(ranked.reset_index(drop=True))
    print(f"records={len(df)} taxa={df.scientificName.nunique()} triples={len(g)}")
    print("grades:", ranked.grade.value_counts().to_dict())
    print(f"\nTop 10 for '{query}':")
    print(ranked[["scientificName", "grade", "cell", "score"]].head(10).to_string(index=False))
    hs = hotspots(ranked)
    print("\nTop hotspot cells:")
    print(hs.head(5).to_string())
    ranked.to_csv("ranked_records.csv", index=False)
    hs.to_csv("hotspots.csv")


if __name__ == "__main__":
    main()
