"""5. adım: aralık ve eksen duyarlılığı (makalede Bölüm 5.4, 6.3 ve 8.4).

Depo kökünde, README'deki Route A dosyaları hazırken çalıştırın:  python robustness.py
Girdi : data/processed/model/model_params.csv
Çıktı : data/processed/model/range_sensitivity.csv  taban aralığı değişince inandırıcılık payları
        data/processed/model/range_required_p.csv   potansiyel/gözlenen B için gereken P endeksi
        data/processed/model/axis_sensitivity.csv   2027: eksenler eşit adımla kaydırılınca rızalı devir

1. range_sensitivity: çekiliş düzeni calibrate_params.monte_carlo ile aynı (ağırlıklar, sınırlarda ±%30, L);
   her satırda yalnızca bir parametrenin aralığı değişir. Tohum ve çekiliş sayısı (20.000) farklı olduğu
   için taban satırı calibration.csv'den 1-2 puan sapar.
2. axis_sensitivity: scenarios_2027.simulate, 5.000 çekiliş, A ~ U(0,1), alıcı var. Taban = 2025 skorları.
   step       : parametrenin göstergeleri ±0,2 (K'de yalnızca ekonomik göstergeler), [0,1]'e kırpılır
   history    : parametrenin bütün göstergeleri, endeksinin 2017-2025'te en düşük / en yüksek olduğu yıldan
   congress   : yürütme sinyali 1 kalır; Kongre skorları 2019 düzeyi (0, 0) / en az kısıtlayıcı (1, 0,8)
"""
import warnings

import numpy as np
import pandas as pd

import calibrate_params as cp
import scenarios_2027 as sc27

YEARS, N, SEED = list(range(2017, 2026)), 20000, 1
PAR = ["K", "B", "P", "p"]
CASES = [("baseline", {}), ("p 0.45-0.75", {"p": (.45, .75)}), ("p 0.30-0.60", {"p": (.3, .6)}), ("p 0.10-0.60", {"p": (.1, .6)}),
         ("p 0.60-0.90", {"p": (.6, .9)}), ("B 4-12", {"B": (4, 12)}), ("B 8-16", {"B": (8, 16)}),
         ("P 2-8", {"P": (2, 8)}), ("P 4-10", {"P": (4, 10)}),
         ("K 0-2", {"K": (0, 2)}), ("K 0-6", {"K": (0, 6)})]


def margins(sc, meta, ranges):
    r = np.random.default_rng(SEED)
    idx, val = {}, {}
    for q in PAR:
        cols = [c for c in sc.columns if meta.loc[c, "param"] == q]
        x = sc.loc[YEARS, cols].values
        w = r.dirichlet(np.ones(len(cols)), N)
        idx[q] = (w @ np.nan_to_num(x).T) / (w @ (~np.isnan(x)).T)
    for q in PAR:
        lo, hi = ranges[q]
        a = lo + abs(lo if lo else 1) * r.uniform(-cp.JITTER, cp.JITTER, N)
        b = hi + abs(hi) * r.uniform(-cp.JITTER, cp.JITTER, N)
        if q == "p":
            a, b = np.clip(a, .05, .95), np.clip(b, .05, .95)
        elif lo == 0:
            a = np.maximum(a, 0)
        a, b = np.minimum(a, b), np.maximum(a, b)
        val[q] = a[:, None] + (b - a)[:, None] * idx[q]
    L = r.uniform(*cp.L_RANGE, N)[:, None]
    return val["K"] - val["P"] - (1 - val["p"]) * L + val["p"] * val["B"]


def range_tables(sc, meta):
    versions = (("gozlenen_B", sc), ("potansiyel_B", cp.potential_b(sc, meta)))
    shares, req, L = [], [], np.mean(cp.L_RANGE)
    for name, change in CASES:
        rg = {**{q: cp.BASE_RANGE[q] for q in PAR}, **change}
        for v, s in versions:
            d = margins(s, meta, rg)
            shares.append({"range": name, "version": v, **dict(zip(map(str, YEARS), (d > 0).mean(0))),
                           "share_2019_lowest": (d.argmin(1) == 2).mean(),
                           "share_late_above_early": (d[:, 5:].mean(1) > d[:, :5].mean(1)).mean()})
            ix = cp.param_index(s, meta).loc[2022:2025]
            x = {q: rg[q][0] + (rg[q][1] - rg[q][0]) * ix[q] for q in PAR}
            preq = x["K"] - (1 - x["p"]) * L + x["p"] * x["B"]
            lo, hi = rg["P"]
            req.append({"range": name, "version": v,
                        **{str(y): z for y, z in ((preq - lo) / (hi - lo)).items()}})
    return pd.DataFrame(shares), pd.DataFrame(req)


def axis_table(sc, meta):
    base = sc.loc[2025]
    R, S, E = "us_congress_restrictive_weight", "us_congress_supportive_weight", "us_executive_positive_signals"
    cols = {q: [c for c in base.index if meta.loc[c, "param"] == q] for q in PAR}
    rows = {("baseline", "", "2025"): base}
    for q in ("K", "P", "p"):
        for d in (-.2, .2):
            r = base.copy()
            c = sc27.K_ECON if q == "K" else cols[q]
            r[c] = (r[c] + d).clip(0, 1)
            rows[("step", q, f"{d:+.1f}")] = r
    ix = cp.param_index(sc, meta).loc[2017:2025]
    for q in PAR:
        for y in (ix[q].idxmin(), ix[q].idxmax()):
            r = base.copy()
            r[cols[q]] = sc.loc[y, cols[q]]
            rows[("history", q, str(y))] = r
    for lab, a, b in (("2019 level", 0., 0.), ("least restrictive", 1., .8)):
        r = base.copy()
        r[R], r[S], r[E] = a, b, 1.
        rows[("congress", "p", lab)] = r
    sim = sc27.simulate(rows, meta, 5000)
    return pd.DataFrame([{"test": k[0], "param": k[1], "level": k[2],
                          **{m: sc27.outcomes(o, True, True)[m] for m in ("inandirici", "rizali_devir")}}
                         for k, o in sim.items()])


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    mp = pd.read_csv(cp.OUT / "model_params.csv")
    sc, meta = cp.proxy_scores(mp, int(mp["year"].min()), int(mp["year"].max()))
    shares, req = range_tables(sc, meta)
    for df, f in ((shares, "range_sensitivity"), (req, "range_required_p"), (axis_table(sc, meta), "axis_sensitivity")):
        df.round(4).to_csv(cp.OUT / f"{f}.csv", index=False)
        print(f"\n[{f}]\n" + df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
