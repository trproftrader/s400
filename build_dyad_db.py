"""build_vector.py çıktısından temiz, status etiketli tek bir SQLite veritabanı üretir.

Doğrudan kullanım:
    python build_dyad_db.py data/processed/dyad_vector_wide.csv data/processed/dyad_vector_long.csv \
                            data/processed/dyad_panel.sqlite
collect_model_data.py bu modülü build_db() ile kendisi çağırır.

Temel ilke: her değer bir 'status' etiketi taşır; hiçbir kaynak sorunu sessizce düzeltilmez.
  observed         kaynakta raporlanmış değer
  structural_zero  yokluğun 0 anlamına geldiği hücre (ör. ATOP'ta ittifak kaydı olmayan ikili)
  mirror           partnerin raporundan türetilmiş değer (standart ayna-istatistik uygulaması)
  derived          başka gözlenen değişkenlerden hesaplanmış değer
  source_imputed   kaynağın kendi tahmini (ör. IMF'nin Rusya 2022+ tahmini) — katı panelde YOK
  carried_forward  son gözlemin ileri taşınması (ATOP 2018 sonrası) — katı panelde YOK
  suspect          raporlama artefaktı olduğu güçlü biçimde düşünülen değer — katı panelde YOK

Yön kuralı (tüm tablolarda): src -> tgt AKIŞI. Ticaret: src ihracatçı, tgt ithalatçı.
Enerji: src tedarikçi, tgt ithalatçı. Silah: src tedarikçi, tgt alıcı. Olay: src aktör, tgt hedef.

Güvenilir raporlayıcılar config.TRADE_RELIABLE_UNTIL'den, şüpheli enerji akışları
config.ENERGY_SUSPECT'ten okunur. Girdide bulunmayan kaynak aileleri atlanır ve
quality_issues tablosuna yazılır.
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config

CIF = getattr(config, "TRADE_CIF_FACTOR", 1.06)
ATOP_LAST_YEAR = 2018
STRICT = ("observed", "structural_zero", "mirror", "derived")
K = ["year", "src", "tgt"]


def _reliable(country: str, year: int) -> bool:
    until = config.TRADE_RELIABLE_UNTIL.get(country, 9999)
    return until is not None and year <= until


def build_db(w: pd.DataFrame, raw_long: pd.DataFrame, out_path, meta: dict | None = None) -> dict:
    """Geniş tabloyu (build_vector çıktısı) temizleyip out_path'e SQLite olarak yazar.
    Özet sözlük döndürür."""
    out_path = Path(out_path)
    w = w.sort_values(K).reset_index(drop=True)
    idx = w.set_index(K)
    rev = w.rename(columns={"src": "tgt", "tgt": "src"}).set_index(K).reindex(idx.index)
    yr = pd.Series(idx.index.get_level_values("year"), index=idx.index).astype(int)
    src = pd.Series(idx.index.get_level_values("src"), index=idx.index)
    tgt = pd.Series(idx.index.get_level_values("tgt"), index=idx.index)
    obs, issues = [], []

    def has(*cols):
        return all(c in w.columns for c in cols)

    def get(frame, col):
        return frame[col] if col in frame.columns else pd.Series(np.nan, index=idx.index)

    def add(var, values, status, note=""):
        s = pd.Series(values, index=idx.index)
        st = status if isinstance(status, pd.Series) else pd.Series(status, index=idx.index)
        nt = note if isinstance(note, pd.Series) else pd.Series(note, index=idx.index)
        for key, v in s.items():
            if pd.notna(v):
                obs.append((*key, var, float(v), st[key], nt[key]))

    # ---------------- TİCARET (akış src -> tgt) ----------------
    if has("trade_exports_usd") or has("trade_imports_usd"):
        exp_rep, imp_rep = get(idx, "trade_exports_usd"), get(rev, "trade_imports_usd")
        exp_ok = pd.Series([_reliable(a, y) for a, y in zip(src, yr)], index=idx.index)
        imp_ok = pd.Series([_reliable(b, y) for b, y in zip(tgt, yr)], index=idx.index)
        never = pd.Series([config.TRADE_RELIABLE_UNTIL.get(a, 9999) is None for a in src], index=idx.index)
        exp_st = pd.Series("observed", index=idx.index).mask(~exp_ok & never, "mirror") \
            .mask(~exp_ok & ~never, "source_imputed")
        exp_nt = pd.Series("", index=idx.index).mask(~exp_ok & never, "raporlamayan ülke; kaynak partner beyanından türetmiş") \
            .mask(~exp_ok & ~never, "raporlayıcı bu yıl güvenilir değil; kaynak tahmini")
        imp_st = pd.Series("observed", index=idx.index).mask(~imp_ok, "source_imputed")
        imp_nt = pd.Series("", index=idx.index).mask(~imp_ok, "ithalatçı bu yıl güvenilir raporlayıcı değil")
        add("trade_exp_reported_usd", exp_rep, exp_st, exp_nt)
        add("trade_imp_reported_usd", imp_rep, imp_st, imp_nt)

        ok_imp = imp_rep.notna() & (imp_st == "observed")
        ok_exp = exp_rep.notna() & (exp_st == "observed")
        best = pd.Series(np.nan, index=idx.index)
        best_st = pd.Series("", index=idx.index)
        best[ok_imp], best_st[ok_imp] = imp_rep[ok_imp], "derived"
        fb = ~ok_imp & ok_exp
        best[fb], best_st[fb] = exp_rep[fb] * CIF, "mirror"
        add("trade_flow_best_usd", best, best_st,
            pd.Series(np.where(fb, f"ithalatçı beyanı yok/güvenilmez; ihracatçı beyanı x{CIF}",
                               "ithalatçı beyanı (CIF)"), index=idx.index))
        add("trade_flow_best_log", np.log(best.where(best > 0)), best_st)
        gap = np.log(imp_rep / exp_rep).where(ok_imp & ok_exp & (imp_rep > 0) & (exp_rep > 0))
        add("trade_mirror_gap", gap, "derived", "log(ithalatçı/ihracatçı beyanı); iki taraf da güvenilir")
        add("trade_share_of_exporter_exports", get(idx, "trade_export_share"), exp_st, exp_nt)
        add("trade_share_of_importer_imports", get(rev, "trade_import_share"), imp_st, imp_nt)
    else:
        issues.append(("trade", "ticaret sütunları girdide yok", "aile atlandı"))

    # ---------------- ENERJİ (HS27, tedarikçi src -> ithalatçı tgt; ithalatçı beyanı) ----------------
    if has("energy_imports_usd"):
        en_st = pd.Series("observed", index=idx.index)
        en_nt = pd.Series("", index=idx.index)
        for sup, imp, y0 in getattr(config, "ENERGY_SUSPECT", []):
            m = (src == sup) & (tgt == imp) & (yr >= y0)
            en_st[m] = "suspect"
            en_nt[m] = "bilinen raporlama artefaktı (config.ENERGY_SUSPECT)"
        add("energy_flow_usd", get(rev, "energy_imports_usd"), en_st, en_nt)
        add("energy_share_of_importer_energy", get(rev, "energy_import_share"), en_st, en_nt)
    else:
        issues.append(("energy", "enerji sütunları girdide yok", "aile atlandı"))

    # ---------------- SİLAH (SIPRI, tedarikçi src -> alıcı tgt) ----------------
    if has("sipri_tiv"):
        add("arms_tiv", idx["sipri_tiv"], "observed")
        add("arms_share_of_recipient", get(idx, "sipri_import_share"), "observed",
            "alıcının o yılki toplam ithalatı 0 ise tanımsız")
        t = idx["sipri_tiv"].reset_index().sort_values(K)
        t["tiv3"] = t.groupby(["src", "tgt"])["sipri_tiv"].transform(lambda s: s.rolling(3, min_periods=3).sum())
        add("arms_tiv_3yr", t.set_index(K)["tiv3"].reindex(idx.index), "derived", "t-2..t toplamı")
    else:
        issues.append(("arms", "SIPRI sütunları girdide yok", "aile atlandı"))

    # ---------------- İTTİFAK (ATOP, simetrik) ----------------
    atop = [c for c in ["atop_defense", "atop_offense", "atop_neutral", "atop_nonagg", "atop_consul"]
            if c in w.columns]
    for c in atop:
        v = idx[c].copy()
        st = pd.Series("observed", index=idx.index)
        z = v.isna() & (yr <= ATOP_LAST_YEAR)
        v[z], st[z] = 0.0, "structural_zero"
        add(c, v, st)
        last = v[yr == ATOP_LAST_YEAR].droplevel("year")
        cf = pd.Series([last.get((a, b), np.nan) for (_, a, b) in idx.index], index=idx.index) \
            .where(yr > ATOP_LAST_YEAR)
        add(c, cf, "carried_forward", f"ATOP {ATOP_LAST_YEAR}'de bitiyor; son değer taşındı")
    if not atop:
        issues.append(("atop", "ATOP sütunları girdide yok", "aile atlandı"))

    # ---------------- BM OYLAMA ----------------
    if has("un_ideal_dist"):
        add("un_ideal_dist", idx["un_ideal_dist"], "observed")
    else:
        issues.append(("un", "BM ideal nokta sütunu girdide yok", "aile atlandı"))

    panel_obs = pd.DataFrame(obs, columns=K + ["variable", "value", "status", "note"])

    # ---------------- OLAYLAR (ayrı modül; kapsanan yıllar veriden okunur) ----------------
    ev = pd.DataFrame()
    if has("ev_n_events"):
        types = sorted({c[len("ev_type_"):] for c in w.columns if c.startswith("ev_type_")
                        and not c.endswith(("_share", "_sshare"))})
        covered = w.loc[w["ev_n_events"].notna(), "year"]
        ev = w[w["year"].between(covered.min(), covered.max())][
            K + [c for c in w.columns if c.startswith("ev_")]].copy()
        ev["coverage"] = np.where(ev["ev_n_events"].isna(), "no_record", "observed")
        for t in types:
            ev[f"ev_rawshare_{t}"] = (ev[f"ev_type_{t}"] / ev["ev_n_events"]).where(ev["ev_n_events"] > 0)
        ev["low_n_flag"] = (ev["ev_n_events"] < 10).astype("Int64").where(ev["ev_n_events"].notna())
        coop = [t for t in ("agree", "consult", "support", "cooperate") if f"ev_type_{t}" in ev.columns]
        if coop and ev["ev_n_events"].sum() > 0:
            share = ev[[f"ev_type_{t}" for t in coop]].sum().sum() / ev["ev_n_events"].sum()
            if share < 0.05:
                issues.append(("events", f"sözlü işbirliği türlerinin payı %{100 * share:.1f}; kaynakta "
                               "bu türler eksik kodlanmış olabilir (POLECAT tanı moduna bakın)",
                               "olay modülü ayrı tabloda; çekirdek panele alınmadı"))

    # ---------------- GENİŞ PANELLER ----------------
    order = list(dict.fromkeys(panel_obs["variable"]))

    def widen(df):
        if df.empty:
            return idx.index.to_frame(index=False)
        p = df.pivot_table(index=K, columns="variable", values="value", aggfunc="first")
        return p.reindex(columns=[c for c in order if c in p.columns]).reindex(idx.index).reset_index()

    strict = widen(panel_obs[panel_obs["status"].isin(STRICT)])
    extended = widen(panel_obs)

    s = strict.copy()
    s["pair"] = ["-".join(sorted((a, b))) for a, b in zip(s["src"], s["tgt"])]
    g = s.groupby(["year", "pair"])
    pair = g.size().rename("n_directed").reset_index()
    if "trade_flow_best_usd" in s.columns:
        tot = g["trade_flow_best_usd"].sum(min_count=2).rename("trade_total_best_usd")
        pair = pair.merge(tot.reset_index(), on=["year", "pair"])
        pair["trade_total_best_log"] = np.log(pair["trade_total_best_usd"])
    for col, fn in (("arms_tiv", "sum"), ("atop_defense", "max"), ("un_ideal_dist", "first")):
        if col in s.columns:
            pair = pair.merge(g[col].agg(fn).reset_index(), on=["year", "pair"])

    codebook = pd.DataFrame(
        [(v, panel_obs.loc[panel_obs.variable == v, "status"].value_counts().to_dict().__repr__())
         for v in order], columns=["variable", "status_counts"])
    issues_df = pd.DataFrame(issues, columns=["family", "issue", "handling"])
    info = {"built_at": datetime.now().isoformat(timespec="seconds"),
            "start": int(w["year"].min()), "end": int(w["year"].max()), **(meta or {})}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    with sqlite3.connect(out_path) as con:
        for name, df in [("observations", panel_obs), ("panel_directed", strict),
                         ("panel_directed_extended", extended), ("panel_pair", pair),
                         ("events_dyad_year", ev), ("variables", codebook), ("quality_issues", issues_df),
                         ("raw_long", raw_long), ("build_info", pd.DataFrame([info]))]:
            if df.columns.empty:   # ör. olay verisi hiç yoksa: boş ama geçerli tablo
                df = pd.DataFrame({"note": pd.Series(dtype=str)})
            df.to_sql(name, con, if_exists="replace", index=False)
        con.executescript("""
        CREATE INDEX IF NOT EXISTS ix_obs ON observations(variable, year, src, tgt);
        DROP VIEW IF EXISTS status_summary;
        CREATE VIEW status_summary AS
          SELECT variable, status, COUNT(*) n, MIN(year) first_year, MAX(year) last_year
          FROM observations GROUP BY variable, status;
        """)
    return {"observations": len(panel_obs), "strict_columns": strict.shape[1] - 3,
            "events_rows": len(ev), "issues": len(issues_df), **info}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    wide_path, long_path, out = sys.argv[1:4]
    summary = build_db(pd.read_csv(wide_path), pd.read_csv(long_path), out)
    pref = Path(out).with_suffix("")
    with sqlite3.connect(out) as con:
        pd.read_sql("select * from panel_directed", con).to_csv(f"{pref}_directed.csv", index=False)
        pd.read_sql("select * from panel_pair", con).to_csv(f"{pref}_pair.csv", index=False)
    print(summary)
