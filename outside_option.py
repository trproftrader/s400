"""4a. adım: dış seçenek (S-400'ü tutarken kısmi ödül, ör. F-16) ile genişletilmiş model.

Genişletme:
  Türkiye'nin S-400'ü tutarken de alabildiği bir ikame A (F-16 satışı ve modernizasyonu) iki yoldan etki eder:
    statükonun maliyeti düşer      K  → K - A   (hava gücündeki açığın bir kısmı kapanır)
    dönüşün marjinal faydası düşer  B  → B - A   (F-35'in getirisi, zaten alınan F-16'nın üstüne gelir)
  Marj:  m_A = (K - A) - P - (1-p)L + p(B - A) = m - (1 + p)A
  Tehdit inandırıcı ⇔ m > (1 + p)A.   Gereken en küçük ikame: A* = m / (1 + p)  (m > 0 ise).

Erişilebilirlik a(t): 2022-2023 yalnızca yürütmenin sinyali (E27) → 0,5; 2024'ten itibaren Kongre bildirimi
ve satış (E16) → 1. Önceki yıllarda 0. A(t) = A_düzey · a(t).

Çıktı: data/processed/model/outside_option.csv  (sürüm, yıl, A_düzey, inandırıcılık payı)
       data/processed/model/outside_option_required.csv  (sürüm, yıl, A* medyanı ve %10-%90)
       data/processed/model/outside_option_report.txt
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate_params as cp

OUT = Path("data/processed/model")
AVAIL = {2022: 0.5, 2023: 0.5}          # sinyal dönemi
AVAIL_FULL_FROM = 2024                  # satış bildirimi (E16)
A_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]


def availability(years) -> np.ndarray:
    return np.array([1.0 if y >= AVAIL_FULL_FROM else AVAIL.get(int(y), 0.0) for y in years])


def draws(sc, meta, n, seed=11):
    """calibrate_params.monte_carlo ile aynı çekiliş düzeni; her çekilişte marj ve p'yi döndürür."""
    rng = np.random.default_rng(seed)
    years = sc.index.values
    by_par = {par: [c for c in sc.columns if meta.loc[c, "param"] == par] for par in cp.PARAMS}
    M, Pp = np.empty((n, len(years))), np.empty((n, len(years)))
    for i in range(n):
        wts = {}
        for cols in by_par.values():
            wts.update(dict(zip(cols, rng.dirichlet(np.ones(len(cols))) * len(cols))))
        idx = cp.param_index(sc, meta, wts)
        val = {}
        for par, (lo, hi) in cp.BASE_RANGE.items():
            a = lo + abs(lo if lo else 1) * rng.uniform(-cp.JITTER, cp.JITTER)
            b = hi + abs(hi) * rng.uniform(-cp.JITTER, cp.JITTER)
            if par == "p":
                a, b = np.clip([a, b], 0.05, 0.95)
            elif lo == 0:            # K ve κ: maliyet, tanım gereği negatif olamaz
                a = max(a, 0.0)
            a, b = min(a, b), max(a, b)
            s = idx[par] if par in idx else pd.Series(0.5, index=years)
            val[par] = (a + (b - a) * s.reindex(years)).values
        L = rng.uniform(*cp.L_RANGE)
        kstar = val["P"] + (1 - val["p"]) * L - val["p"] * val["B"]
        M[i], Pp[i] = val["K"] - kstar, val["p"]
    return years, M, Pp


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--from-year", type=int, default=2017)
    a = ap.parse_args()
    mp = pd.read_csv(OUT / "model_params.csv")
    sc0, meta = cp.proxy_scores(mp, int(mp["year"].min()), int(mp["year"].max()))
    share_rows, req_rows = [], []
    for version, sc in (("gozlenen_B", sc0), ("potansiyel_B", cp.potential_b(sc0, meta))):
        years, M, Pp = draws(sc, meta, a.draws)
        keep = years >= a.from_year
        years, M, Pp = years[keep], M[:, keep], Pp[:, keep]
        av = availability(years)
        for A in A_GRID:
            cred = (M - (1 + Pp) * A * av) > 0
            for j, y in enumerate(years):
                share_rows.append({"version": version, "year": int(y), "A_level": A,
                                   "share_credible": float(np.nanmean(cred[:, j]))})
        need = np.where(M > 0, M / (1 + Pp), 0.0)
        for j, y in enumerate(years):
            req_rows.append({"version": version, "year": int(y),
                             "A_required_p10": float(np.nanpercentile(need[:, j], 10)),
                             "A_required_median": float(np.nanmedian(need[:, j])),
                             "A_required_p90": float(np.nanpercentile(need[:, j], 90)),
                             "B_median": None})
    share = pd.DataFrame(share_rows)
    req = pd.DataFrame(req_rows).drop(columns="B_median")
    share.round(4).to_csv(OUT / "outside_option.csv", index=False)
    req.round(4).to_csv(OUT / "outside_option_required.csv", index=False)
    rep = ["Dış seçenekli model: m_A = m - (1+p)A", f"erişilebilirlik: 2022-23 = 0,5 (sinyal), {AVAIL_FULL_FROM}+ = 1", ""]
    for v in share["version"].unique():
        t = share[share["version"] == v].pivot(index="A_level", columns="year", values="share_credible")
        rep += [f"[{v}] inandırıcılık payı, A düzeyine göre", t.round(2).to_string(), ""]
        r = req[req["version"] == v].set_index("year")
        rep += [f"[{v}] tehdidi inandırıcılık dışına itmek için gereken en küçük A (A*)", r.round(2).to_string(), ""]
    (OUT / "outside_option_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
