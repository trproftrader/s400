"""4b. adım: 2027 senaryoları.

Veri 2025'te bitiyor. Her senaryo, 2025'in gösterge skorlarını (0-1, yönlendirilmiş) eksenlere göre kaydırarak
2027 için bir skor satırı kurar; sonra aynı Monte Carlo çekilişleriyle (ağırlıklar, ölçek sınırları, L, m,
W'nin yönü) oyunu çözer. Bütün senaryolar aynı çekilişleri kullanır; farklar yalnızca senaryodan gelir.

Eksenler (skor kaydırmaları; skorlar [0, 1]'e kırpılır):
  p  yuksek : Kongre kısıtlayıcı skoru 1 (en az kısıtlayıcı yıl düzeyi), destekleyici 0,8, yürütme sinyali 1
     orta   : Kongre 2025 düzeyinde, yürütme sinyali 1            (2026 olayları: E20, E21)
     dusuk  : Kongre kısıtlayıcı skoru 0 (2019 düzeyi), destekleyici 0, yürütme sinyali 0
  K  dusus  : ekonomik K göstergeleri -0,2 (yaptırım kuklaları 1 kalır: CAATSA ve F-35 dışlaması sürer)
     sok    : ekonomik K göstergeleri +0,2
  P  savas  : P ve κ göstergeleri 2025 düzeyinde
     ateskes: P göstergeleri -0,15, κ göstergeleri -0,3 (Rusya'nın Türkiye'ye bağımlılığı azalır)
  devir kanalı (uygulanabilirlik):
     alici_var : Rusya'nın şartlı rızası (E18) uygulanabilir
     alici_yok : dost üçüncü ülke bulunamaz; rıza yolu kapalı

Dış seçenek: F-16 2026-27'de tam erişilebilir; A her çekilişte U(0, 1) (merkez 0,5).
Marj: D_A = K - P - (1-p)L + pB - (1+p)A   (makaledeki gösterim)

Sonuçlar (2027, her senaryo için çekiliş payları):
  inandirici    : D_A > 0
  rizali_devir  : alıcı var ve (inandırıcı ya da m > W)         Türkiye sorar, Rusya rıza verir
  tek_tarafli_cikarma : alıcı yok ve inandırıcı                  Türkiye sistemi Rusya'ya rağmen elden çıkarır
                        (ABD/NATO denetimine verir ya da devre dışı bırakır; alıcı gerekmez, ceza P)
  statuko       : geri kalan
Kontrol senaryosu '2025_aynen': 2025 skorları, A = 0, alıcı var → calibration.csv'deki 2025 payını vermeli.
"""
from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate_params as cp

OUT = Path("data/processed/model")
BASE_YEAR = 2025
K_ECON = ["tur_inflation", "tur_energy_import_share", "tur_reserves_months_imports", "tur_current_account_gdp"]
P_AXIS = {"p": ["yuksek", "orta", "dusuk"], "K": ["dusus", "sok"], "P": ["savas", "ateskes"],
          "kanal": ["alici_var", "alici_yok"]}


def scenario_row(base: pd.Series, meta: pd.DataFrame, sp: str, sk: str, sP: str) -> pd.Series:
    r = base.copy()
    has = lambda c: c in r.index
    if sp == "yuksek":
        for c, v in (("us_congress_restrictive_weight", 1.0), ("us_congress_supportive_weight", 0.8),
                     ("us_executive_positive_signals", 1.0)):
            if has(c): r[c] = v
    elif sp == "orta":
        if has("us_executive_positive_signals"): r["us_executive_positive_signals"] = 1.0
    elif sp == "dusuk":
        for c in ("us_congress_restrictive_weight", "us_congress_supportive_weight", "us_executive_positive_signals"):
            if has(c): r[c] = 0.0
    d = {"dusus": -0.2, "sok": 0.2}[sk]
    for c in K_ECON:
        if has(c): r[c] = r[c] + d
    for c in ("us_caatsa_active", "us_f35_exclusion_active"):
        if has(c): r[c] = 1.0
    if sP == "ateskes":
        for c in r.index:
            if meta.loc[c, "param"] == "P": r[c] = r[c] - 0.15
            if meta.loc[c, "param"] == "kappa": r[c] = r[c] - 0.3
    return r.clip(0, 1)


def simulate(rows: dict[str, pd.Series], meta: pd.DataFrame, n: int, seed: int = 23):
    """rows: senaryo adı -> skor satırı. Aynı çekilişlerle her senaryo için (marj, p, W, m, A) döndürür."""
    rng = np.random.default_rng(seed)
    cols = list(next(iter(rows.values())).index)
    S = {k: v.reindex(cols).values.astype(float) for k, v in rows.items()}
    par_of = np.array([meta.loc[c, "param"] for c in cols])
    out = {k: {f: np.empty(n) for f in ("margin", "p", "W", "m", "A")} for k in rows}
    for i in range(n):
        w = np.empty(len(cols))
        for par in cp.PARAMS:
            idx = np.where(par_of == par)[0]
            if len(idx):
                w[idx] = rng.dirichlet(np.ones(len(idx))) * len(idx)
        flip_w = rng.random() < 0.5
        scale = {}
        for par, (lo, hi) in cp.BASE_RANGE.items():
            a = lo + abs(lo if lo else 1) * rng.uniform(-cp.JITTER, cp.JITTER)
            b = hi + abs(hi) * rng.uniform(-cp.JITTER, cp.JITTER)
            if par == "p":
                a, b = np.clip([a, b], 0.05, 0.95)
            elif lo == 0:            # K ve κ: maliyet, tanım gereği negatif olamaz
                a = max(a, 0.0)
            scale[par] = (min(a, b), max(a, b))
        L = rng.uniform(*cp.L_RANGE); m = rng.uniform(*cp.M_RANGE); A = rng.uniform(0, 1)
        for k, s in S.items():
            val = {}
            for par, (a, b) in scale.items():
                idx = np.where((par_of == par) & ~np.isnan(s))[0]
                I = float(np.dot(w[idx], s[idx]) / w[idx].sum()) if len(idx) else 0.5
                if par == "W" and flip_w:
                    I = 1 - I
                val[par] = a + (b - a) * I
            kstar = val["P"] + (1 - val["p"]) * L - val["p"] * val["B"]
            o = out[k]
            o["margin"][i], o["p"][i], o["W"][i], o["m"][i], o["A"][i] = val["K"] - kstar, val["p"], val["W"], m, A
    return out


def outcomes(o: dict, use_A: bool, buyer: bool) -> dict:
    mA = o["margin"] - ((1 + o["p"]) * o["A"] if use_A else 0)
    cred = mA > 0
    consent = (cred | (o["m"] > o["W"])) if buyer else np.zeros_like(cred)
    unilat = np.zeros_like(cred) if buyer else cred
    return {"inandirici": cred.mean(), "rizali_devir": consent.mean(), "tek_tarafli_cikarma": unilat.mean(),
            "statuko": 1 - consent.mean() - unilat.mean(), "marj_medyan": float(np.median(mA))}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    a = ap.parse_args()
    mp = pd.read_csv(OUT / "model_params.csv")
    sc0, meta = cp.proxy_scores(mp, int(mp["year"].min()), int(mp["year"].max()))
    res = []
    for version, sc in (("gozlenen_B", sc0), ("potansiyel_B", cp.potential_b(sc0, meta))):
        base = sc.loc[BASE_YEAR]
        rows = {"2025_aynen": base}
        for sp, sk, sP in itertools.product(P_AXIS["p"], P_AXIS["K"], P_AXIS["P"]):
            rows[f"{sp}|{sk}|{sP}"] = scenario_row(base, meta, sp, sk, sP)
        sim = simulate(rows, meta, a.draws)
        r = outcomes(sim["2025_aynen"], use_A=False, buyer=True)
        res.append({"version": version, "scenario": "2025_aynen", "p": "", "K": "", "P": "", "kanal": "alici_var", **r})
        for key, o in sim.items():
            if key == "2025_aynen":
                continue
            sp, sk, sP = key.split("|")
            for kanal in P_AXIS["kanal"]:
                r = outcomes(o, use_A=True, buyer=(kanal == "alici_var"))
                res.append({"version": version, "scenario": f"{key}|{kanal}", "p": sp, "K": sk, "P": sP,
                            "kanal": kanal, **r})
    df = pd.DataFrame(res)
    df.round(4).to_csv(OUT / "scenarios_2027.csv", index=False)

    rep = ["2027 senaryoları (F-16 ikamesi A ~ U(0,1) dahil)", ""]
    cal = pd.read_csv(OUT / "calibration.csv")
    for v in df["version"].unique():
        c25 = cal[(cal["version"] == v) & (cal["year"] == BASE_YEAR)]["share_credible"].iloc[0]
        chk = df[(df["version"] == v) & (df["scenario"] == "2025_aynen")]["inandirici"].iloc[0]
        rep += [f"[{v}] kontrol: 2025_aynen inandırıcılık {chk:.2f} (calibration.csv: {c25:.2f})"]
        d = df[(df["version"] == v) & (df["scenario"] != "2025_aynen")]
        piv = d.pivot_table(index=["p", "K", "P"], columns="kanal",
                            values=["inandirici", "rizali_devir", "tek_tarafli_cikarma", "statuko"]).round(2)
        rep += [piv.to_string(), ""]
        eff = []
        dv = d[d["kanal"] == "alici_var"]
        for ax in ("p", "K", "P"):
            g = dv.groupby(ax)[["inandirici", "rizali_devir", "statuko"]].mean().round(2)
            eff += [f"  {ax}:", g.to_string(), ""]
        rep += ["Eksen ortalamaları (alıcı var; diğer eksenler üzerinden ortalama):"] + eff
    (OUT / "scenarios_2027_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
