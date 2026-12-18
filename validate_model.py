"""3. adım: modelin yıllık öngörülerini kronolojiyle karşılaştırma.

Girdi : data/processed/model/calibration.csv, model_params.csv, data/raw/chronology/key_events.csv
Çıktı : data/processed/model/decomposition.csv   marjın yıllık değişiminin parametrelere ayrıştırılması
        data/processed/model/required_shift.csv  öngörü ile gerçek hamle arasındaki farkı kapatmak için
                                                 P ya da p'nin ne olması gerekirdi (taban değerlerle)
        data/processed/model/validation.csv      yıl bazında öngörü ve o yılın hamleleri
        data/processed/model/validation_report.txt

Ayrıştırma (taban değerler, L sabit):
  marj = K - K* = K - P - (1-p)L + pB
  Δmarj = ΔK - ΔP + (L + B̄)Δp + p̄ΔB        (p̄, B̄: iki yılın ortalaması; pB çarpımı için kesin)

Gerekli kayma (marj = 0 yapan değer):
  P_gerekli = P + marj          p_gerekli = (P + L - K) / (L + B)
  P endeksi karşılığı = (P_gerekli - P_alt) / (P_üst - P_alt), taban ölçek aralığıyla.
  1'i ya da 2000-2025'te gözlenen en yüksek P endeksini aşan bir gereksinim, ölçülen kanallarla
  açıklanamaz demektir.

Öngörü kuralı: inandırıcılık payı ≥ 0,5 ise 'tehdit inandırıcı: sor / devret' yolu açık; < 0,5 ise 'tut'.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import calibrate_params as cp

OUT = Path("data/processed/model")
EVENTS = Path("data/raw/chronology/key_events.csv")
GAME_START = 2017    # S-400 sözleşmesi: model bu yıldan itibaren anlamlı


def decompose(g: pd.DataFrame, L: float) -> pd.DataFrame:
    g = g.set_index("year").sort_index()
    pm = (g["p_base"] + g["p_base"].shift()) / 2
    bm = (g["B_base"] + g["B_base"].shift()) / 2
    d = pd.DataFrame({
        "margin": g["margin_base"], "d_margin": g["margin_base"].diff(),
        "c_K": g["K_base"].diff(), "c_P": -g["P_base"].diff(),
        "c_p": (L + bm) * g["p_base"].diff(), "c_B": pm * g["B_base"].diff()})
    return d.reset_index()


def required(g: pd.DataFrame, L: float, p_idx: pd.Series) -> pd.DataFrame:
    lo, hi = cp.BASE_RANGE["P"]
    g = g.set_index("year").sort_index()
    preq = g["P_base"] + g["margin_base"]
    return pd.DataFrame({
        "margin": g["margin_base"], "P": g["P_base"], "P_required": preq,
        "P_index": p_idx.reindex(g.index), "P_index_required": (preq - lo) / (hi - lo),
        "p": g["p_base"], "p_required": (g["P_base"] + L - g["K_base"]) / (L + g["B_base"]),
    }).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(EVENTS))
    a = ap.parse_args()
    L = sum(cp.L_RANGE) / 2
    cal = pd.read_csv(OUT / "calibration.csv")
    mp = pd.read_csv(OUT / "model_params.csv")
    sc, meta = cp.proxy_scores(mp, int(mp["year"].min()), int(mp["year"].max()))
    pidx = cp.param_index(sc, meta)["P"]
    pmax_year, pmax = int(pidx.idxmax()), float(pidx.max())

    dec, req = [], []
    for v, g in cal.groupby("version", sort=False):
        dec.append(decompose(g, L).assign(version=v))
        req.append(required(g, L, pidx).assign(version=v))
    dec = pd.concat(dec, ignore_index=True)
    req = pd.concat(req, ignore_index=True)
    req["P_index_max"], req["P_index_max_year"] = round(pmax, 4), pmax_year

    ev = pd.read_csv(a.events, dtype=str)
    ev["year"] = ev["date"].str[:4].astype(int)
    moves = ev.groupby("year").apply(
        lambda x: "; ".join(f"{r.event_id} {r.actor}→{r.target} {r.move_code}" for r in x.itertuples()),
        include_groups=False)
    val = cal[cal["year"] >= GAME_START][["year", "version", "share_credible"]].copy()
    val["prediction"] = val["share_credible"].map(lambda s: "inandırıcı: sor/devret yolu açık" if s >= 0.5
                                                  else ("sınırda: tut" if s >= 0.4 else "tut"))
    val["events"] = val["year"].map(moves).fillna("")
    last = int(cal["year"].max())
    later = [{"year": y, "version": "veri yok", "share_credible": float("nan"), "prediction": "",
              "events": moves[y]} for y in sorted(ev.loc[ev["year"] > last, "year"].unique())]
    if later:
        val = pd.concat([val, pd.DataFrame(later).astype(val.dtypes.to_dict())], ignore_index=True)
    val["events"] = val["events"].fillna("")

    dec.round(4).to_csv(OUT / "decomposition.csv", index=False)
    req.round(4).to_csv(OUT / "required_shift.csv", index=False)
    val.to_csv(OUT / "validation.csv", index=False)
    rep = ["Doğrulama özeti", "",
           f"P endeksinin 2000-{last} en yüksek değeri: {pmax:.2f} ({pmax_year})", ""]
    for v in req["version"].unique():
        r = req[(req["version"] == v) & (req["year"] >= GAME_START)]
        rep += [f"[{v}] gerekli kayma", r.drop(columns="version").round(2).to_string(index=False), ""]
        d = dec[(dec["version"] == v) & (dec["year"] >= GAME_START)]
        rep += [f"[{v}] marj değişiminin ayrıştırması", d.drop(columns="version").round(2).to_string(index=False), ""]
    (OUT / "validation_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
