"""POLECAT olay verisi (ICEWS'in halefi; PLOVER ontolojisi, 2018-).

Erişim: ücretsiz, Harvard Dataverse. Dosyalar büyük olduğundan yalnızca istenen
yıllar indirilir (data/raw/polecat/). İlk çalıştırmada sütun adlarını kontrol edin;
farklıysa config.COLUMN_OVERRIDES["polecat"] ile eşleyin.

Tanı modu (önce bunu çalıştırın; hiçbir şey indirmez, yalnızca eldeki dosyaları okur):
    python -m sources.polecat --diagnose --start 2018 --end 2019
Çıktılar: data/processed/polecat_diagnostics.csv, polecat_sector_values.csv

Özellikler (yönlü, src = eylemi yapan, tgt = hedef; yıllık):
    n_events                    toplam olay sayısı (kapsanan yıllarda olay yoksa 0)
    n_multi                     çok ülkeli alandan (ör. "Russia;Iran") gelen olay sayısı
    type_<plover>               16 PLOVER türünün sayıları (hiç görülmeyen tür açıkça 0)
    type_<plover>_share         HAM pay = sayı / n
    quad_<sınıf>_share          dört temel sınıfın HAM payı
    intensity_mean, intensity_std   ham ortalama ve standart sapma
  config.POLECAT_SMOOTHING_ALPHA > 0 ise ek olarak:
    type_<plover>_sshare, quad_<sınıf>_sshare, intensity_mean_s   yumuşatılmış sürümler

Önceki sürüme göre değişiklikler:
  1. Olaylar 'Event ID' ile tekilleştirilir (komşu yıl dosyaları ve sürüm tekrarları çift sayılmaz).
  2. "Russia;Iran" gibi çok değerli ülke alanları bölünür (config.POLECAT_SPLIT_MULTI).
  3. Sektör filtresi birincil sektöre ya da herhangi bir sektöre uygulanabilir
     (config.POLECAT_SECTOR_FIELD = "primary" | "any").
  4. *_share artık HAM paydır; yumuşatılmış paylar ayrı adla (*_sshare) yazılır.
  5. Dosyaların kapsadığı yıllarda hiç olayı olmayan ikili-yıl 0 olay olarak yazılır (boş değil).
Not: Ham sayılar ülkelerin haber yoğunluğundan etkilenir; payları tercih edin.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

import config
from common import (COUNTRIES, PROCESSED, RAW, LONG_COLS, MissingData, dataverse_download,
                    dataverse_list_files, directed_dyads, find_files, keep_quad, name_to_iso,
                    read_any, to_long)
from ._util import col

PLOVER = ["agree", "consult", "support", "concede", "cooperate", "aid", "retreat", "request",
          "accuse", "reject", "threaten", "protest", "sanction", "mobilize", "coerce", "assault"]
QUADS = ["verbal_cooperation", "material_cooperation", "verbal_conflict", "material_conflict"]
COOP = ["agree", "consult", "support", "cooperate", "aid"]
SEP = ";"
KEYS = ["year", "src", "tgt"]


def _cfg(name, default):
    return getattr(config, name, default)


def _file_year(name: str) -> int | None:
    m = re.search(r"(?<!\d)(20[12]\d)(?!\d)", name)
    return int(m.group(1)) if m else None


def _ensure_files(folder, years, offline):
    """İstenen yıllardan klasörde olmayanları indirir; yalnızca istenen yılların dosyalarını döndürür.
    Olay tarihi komşu yıla taşabildiği için bir yıl öncesi ve sonrasının dosyası da okunur
    (tekrarlar Event ID ile ayıklanır)."""
    want = set(range(max(min(years) - 1, 2018), max(years) + 2))
    local = [f for f in find_files(folder, ["*.zip", "*.csv", "*.tsv", "*.tab", "*.txt"]) if f.is_file()]
    have = {_file_year(f.name) for f in local}
    missing = sorted(y for y in want if y not in have)
    if missing and not offline:
        try:
            listing = dataverse_list_files(config.POLECAT_PID)
        except MissingData:
            if not local:
                raise
            print("  [polecat] Dataverse'e ulaşılamadı; yalnızca eldeki dosyalar kullanılıyor.", file=sys.stderr)
            listing = []
        pick = [f for f in listing if _file_year(f["filename"]) in missing
                and re.search(r"\.(zip|csv|tsv|tab|txt)$", f["filename"], re.I)
                and not (folder / f["filename"]).exists()]
        if pick:
            total = sum(f["size"] or 0 for f in pick) / 1e9
            print(f"  [polecat] {len(pick)} dosya indirilecek (~{total:.1f} GB): "
                  + ", ".join(f["filename"] for f in pick), file=sys.stderr)
            for f in pick:
                local.append(dataverse_download(f["id"], folder / f["filename"]))
    use = [f for f in local if _file_year(f.name) in want or _file_year(f.name) is None]
    if not use and not offline:
        raise MissingData("POLECAT'te istenen yıllar için dosya bulunamadı (veri 2018'de başlıyor).")
    return use


def _slug(x) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_")


# ---------------------------------------------------------------- sütunlar ve ayrıştırma
def _resolve(df: pd.DataFrame) -> dict:
    c = {
        "src": col(df, "polecat", "src", ["actor country", "actor_country", "actor_country_code",
                                           "source_country", "actor_iso3"]),
        "tgt": col(df, "polecat", "tgt", ["recipient country", "recipient_country",
                                           "recipient_country_code", "target_country", "recipient_iso3"]),
        "date": col(df, "polecat", "date", ["event date", "event_date", "story date", "date"]),
        "etype": col(df, "polecat", "etype", ["event type", "event_type", "plover_type"]),
        "quad": col(df, "polecat", "quad", ["quad code", "quad_code", "quadclass", "quad_class"],
                    required=False),
        "g": col(df, "polecat", "intensity", ["event intensity", "intensity", "goldstein",
                                              "goldstein_score"], required=False),
        "id": col(df, "polecat", "event_id", ["event id", "event_id", "eventid", "id"], required=False),
        "src_sector": col(df, "polecat", "src_sector", ["primary actor sector", "actor sector",
                                                        "actor_primary_sector"], required=False),
        "tgt_sector": col(df, "polecat", "tgt_sector", ["primary recipient sector", "recipient sector",
                                                        "recipient_primary_sector"], required=False),
        "src_sectors": col(df, "polecat", "src_sectors", ["actor sectors", "actor_sectors"], required=False),
        "tgt_sectors": col(df, "polecat", "tgt_sectors", ["recipient sectors", "recipient_sectors"],
                           required=False),
    }
    return c


def _iso_lists(s: pd.Series, split: bool) -> pd.Series:
    """Ülke alanını dörtlü ISO3 listesine çevirir. split=False eski davranıştır:
    "Russia;Iran" tanınmaz ve olay düşer."""
    cache = {}
    for v in pd.unique(s.dropna().astype(str)):
        out = []
        for part in (v.split(SEP) if split else [v]):
            iso = name_to_iso(part.strip())
            if iso and iso not in out:
                out.append(iso)
        cache[v] = out
    return s.map(lambda x: cache.get(str(x), []) if pd.notna(x) else [])


def _sector_sets(s: pd.Series | None, index) -> pd.Series:
    if s is None:
        return pd.Series([frozenset()] * len(index), index=index)
    cache = {v: frozenset(p.strip().upper() for p in v.split(SEP) if p.strip())
             for v in pd.unique(s.dropna().astype(str))}
    return s.map(lambda x: cache.get(str(x), frozenset()) if pd.notna(x) else frozenset())


def _prepare(df: pd.DataFrame, c: dict, split: bool) -> pd.DataFrame:
    """Her satır bir olay: kimlik, yıl, tür, sınıf, yoğunluk, ülke listeleri, sektör kümeleri."""
    idx = df.index
    eid = df[c["id"]].astype("string") if c["id"] else pd.Series(pd.NA, index=idx, dtype="string")
    multi = pd.Series(False, index=idx)
    for k in ("src", "tgt"):
        multi |= df[c[k]].astype(str).str.contains(SEP, regex=False)
    base = pd.DataFrame({
        "eid": eid,
        "year": pd.to_datetime(df[c["date"]], errors="coerce").dt.year,
        "etype": df[c["etype"]].map(_slug),
        "quad": df[c["quad"]].map(_slug) if c["quad"] else np.nan,
        "g": pd.to_numeric(df[c["g"]], errors="coerce") if c["g"] else np.nan,
        "a_list": _iso_lists(df[c["src"]], split),
        "r_list": _iso_lists(df[c["tgt"]], split),
        "multi": multi,
    })
    for side in ("src", "tgt"):
        prim = _sector_sets(df[c[f"{side}_sector"]] if c[f"{side}_sector"] else None, idx)
        anys = _sector_sets(df[c[f"{side}_sectors"]] if c[f"{side}_sectors"] else None, idx)
        base[f"{side}_prim"] = prim
        base[f"{side}_any"] = [a | b for a, b in zip(prim, anys)]
    return base.dropna(subset=["year"])


def _sector_mask(base: pd.DataFrame, c: dict, sectors, field: str) -> pd.Series:
    if not sectors:
        return pd.Series(True, index=base.index)
    need = ["src_sector", "tgt_sector"] if field == "primary" else ["src_sector", "tgt_sector",
                                                                     "src_sectors", "tgt_sectors"]
    if field == "primary" and not all(c[k] for k in need):
        raise KeyError("[polecat] sektör filtresi açık ama birincil sektör sütunları bulunamadı; "
                       "COLUMN_OVERRIDES['polecat'] ile 'src_sector'/'tgt_sector' eşleyin "
                       "ya da POLECAT_STATE_SECTORS = None yapın.")
    allowed = frozenset(s.upper() for s in sectors)
    k = "prim" if field == "primary" else "any"
    return (base[f"src_{k}"].map(lambda s: bool(s & allowed))
            & base[f"tgt_{k}"].map(lambda s: bool(s & allowed)))


def _dyads(base: pd.DataFrame) -> pd.DataFrame:
    """Olayları dörtlü içindeki yönlü ikililere açar (çok ülkeli alan -> birden çok ikili)."""
    d = base[(base["a_list"].str.len() > 0) & (base["r_list"].str.len() > 0)]
    d = (d.explode("a_list").explode("r_list")
          .rename(columns={"a_list": "src", "r_list": "tgt"}))
    d = d[d["src"] != d["tgt"]]
    return d[["eid", "year", "src", "tgt", "etype", "quad", "g", "multi"]]


def _dedupe(df: pd.DataFrame, extra: list[str], label: str) -> pd.DataFrame:
    has = df["eid"].notna()
    if not has.any():
        print(f"  [polecat] UYARI: Event ID sütunu yok; {label} tekilleştirilemedi.", file=sys.stderr)
        return df
    before = len(df)
    out = pd.concat([df[has].drop_duplicates(["eid", *extra]), df[~has]], ignore_index=True)
    if before - len(out):
        print(f"  [polecat] {label}: {before - len(out)} tekrar satır atıldı ({before} -> {len(out)}).",
              file=sys.stderr)
    return out


# ---------------------------------------------------------------- paylar
def _world_dist(prior: pd.DataFrame, column: str, cats: list[str]) -> pd.DataFrame:
    glob = (prior.dropna(subset=[column]).groupby(["year", column]).size()
            .unstack(fill_value=0).reindex(columns=cats, fill_value=0))
    return glob.div(glob.sum(axis=1).replace(0, np.nan), axis=0)


def _shares(counts: pd.DataFrame, prior: pd.DataFrame, column: str, alpha: float):
    n = counts.sum(axis=1)
    raw = counts.div(n.replace(0, np.nan), axis=0)
    if alpha <= 0:
        return raw, None
    p = _world_dist(prior, column, list(counts.columns))
    p = p.reindex(counts.index.get_level_values("year")).set_axis(counts.index)
    return raw, (counts + alpha * p).div(n + alpha, axis=0)


# ---------------------------------------------------------------- ana yükleyici
def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    folder = raw_dir / "polecat"
    files = _ensure_files(folder, years, offline)
    if not files:
        raise MissingData(f"POLECAT dosyası yok ({folder}).")
    sectors = config.POLECAT_STATE_SECTORS
    field = _cfg("POLECAT_SECTOR_FIELD", "primary")
    split = _cfg("POLECAT_SPLIT_MULTI", True)
    alpha = _cfg("POLECAT_SMOOTHING_ALPHA", 0) or 0

    frames, priors = [], []
    for f in files:
        df = read_any(f)
        c = _resolve(df)
        base = _prepare(df, c, split)
        base = base[_sector_mask(base, c, sectors, field)]
        priors.append(base[["eid", "year", "etype", "quad", "g"]])  # dünya geneli dağılım
        frames.append(keep_quad(_dyads(base), years))
        del df, base
    prior = _dedupe(pd.concat(priors, ignore_index=True), [], "dünya geneli")
    ev = _dedupe(pd.concat(frames, ignore_index=True), ["src", "tgt"], "dörtlü ikililer")
    covered = sorted(set(prior["year"].astype(int)) & set(years))
    if not covered:
        return pd.DataFrame(columns=LONG_COLS)
    last = prior.loc[prior["year"] == max(covered)]
    print(f"  [polecat] kapsanan yıllar: {covered}; son yıldaki olay sayısı (dünya): {len(last)}",
          file=sys.stderr)

    # Kapsanan yıllardaki tüm yönlü ikililer: olay yoksa 0 (eksik değil)
    grid = pd.MultiIndex.from_tuples([(y, a, b) for y in covered for a, b in directed_dyads()],
                                     names=KEYS)
    ev = ev[ev["year"].isin(covered)]
    out = ev.groupby(KEYS).size().rename("n_events").reindex(grid, fill_value=0).to_frame()
    out["n_multi"] = ev.groupby(KEYS)["multi"].sum().reindex(grid, fill_value=0)

    types = ev.pivot_table(index=KEYS, columns="etype", aggfunc="size", fill_value=0)
    cats = PLOVER + sorted(set(types.columns) - set(PLOVER))
    types = types.reindex(index=grid, columns=cats, fill_value=0)
    out = out.join(types.add_prefix("type_"))
    raw, sm = _shares(types, prior, "etype", alpha)
    out = out.join(raw.add_prefix("type_").add_suffix("_share"))
    if sm is not None:
        out = out.join(sm.add_prefix("type_").add_suffix("_sshare"))

    if ev["quad"].notna().any():
        qs = ev.pivot_table(index=KEYS, columns="quad", aggfunc="size", fill_value=0)
        qcats = QUADS + sorted(set(qs.columns) - set(QUADS))
        qs = qs.reindex(index=grid, columns=qcats, fill_value=0)
        raw, sm = _shares(qs, prior, "quad", alpha)
        out = out.join(raw.add_prefix("quad_").add_suffix("_share"))
        if sm is not None:
            out = out.join(sm.add_prefix("quad_").add_suffix("_sshare"))

    if ev["g"].notna().any():
        gs = ev.groupby(KEYS)["g"].agg(["sum", "count", "mean", "std"]).reindex(grid)
        out["intensity_mean"], out["intensity_std"] = gs["mean"], gs["std"]
        if alpha > 0:
            gmean = prior.dropna(subset=["g"]).groupby("year")["g"].mean()
            m0 = gmean.reindex(grid.get_level_values("year")).to_numpy()
            out["intensity_mean_s"] = ((gs["sum"].fillna(0) + alpha * m0)
                                       / (gs["count"].fillna(0) + alpha)).to_numpy()

    out = out.reset_index()
    feats = [c for c in out.columns if c not in KEYS]
    return to_long(out, feats, prefix="ev_")


# ---------------------------------------------------------------- tanı modu
def diagnose(years, raw_dir=RAW, out_dir=PROCESSED, offline=True) -> pd.DataFrame:
    """Eski ve yeni ayrıştırma seçeneklerini aynı ham dosyalar üzerinde karşılaştırır."""
    folder = raw_dir / "polecat"
    files = _ensure_files(folder, years, offline)
    if not files:
        raise MissingData(f"Tanı için {folder} içinde POLECAT dosyası yok.")
    S = config.POLECAT_STATE_SECTORS
    variants = {
        "A_eski": dict(split=False, sectors=S, field="primary"),
        "B_bolunmus_filtresiz": dict(split=True, sectors=None, field="primary"),
        "C_bolunmus_birincil": dict(split=True, sectors=S, field="primary"),
        "D_bolunmus_herhangi": dict(split=True, sectors=S, field="any"),
    }
    labels = {"A_eski": "eski davranış (bölmeden + birincil sektör)",
              "B_bolunmus_filtresiz": "çok ülkeli bölünmüş, sektör filtresi yok",
              "C_bolunmus_birincil": "bölünmüş + birincil sektör filtresi",
              "D_bolunmus_herhangi": "bölünmüş + herhangi bir sektör eşleşirse"}
    dy = {k: [] for k in variants}
    world = Counter()
    sec = Counter()
    stats = Counter()
    for f in files:
        print(f"  [polecat] okunuyor: {f.name}", file=sys.stderr)
        df = read_any(f)
        c = _resolve(df)
        stats["satır"] += len(df)
        if c["id"]:
            stats["kimlikli satır"] += df[c["id"]].notna().sum()
            stats["dosya içi tekrar kimlik"] += df[c["id"]].dropna().duplicated().sum()
        prep = {s: _prepare(df, c, s) for s in (False, True)}
        b = prep[True]
        touches = (b["a_list"].str.len() > 0) | (b["r_list"].str.len() > 0)
        stats["dörtlüden ülke geçen satır"] += touches.sum()
        stats["...bunlardan çok ülkeli alan"] += (touches & b["multi"]).sum()
        world.update(b.loc[b["year"].isin(years), "etype"].dropna())
        for name, v in variants.items():
            base = prep[v["split"]]
            if v["sectors"] and v["field"] == "primary" and not (c["src_sector"] and c["tgt_sector"]):
                continue
            base = base[_sector_mask(base, c, v["sectors"], v["field"])]
            dy[name].append(keep_quad(_dyads(base), years))
        nofilter = keep_quad(_dyads(b), years)
        bb = b.loc[nofilter.index.unique()]
        for side in ("src", "tgt"):
            sec.update((side, ",".join(sorted(s)) or "(boş)") for s in bb[f"{side}_prim"])
        del df, prep, b

    rows = []
    for name, parts in dy.items():
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        n_before = len(d)
        d = _dedupe(d, ["src", "tgt"], f"tanı {name}")
        stats[f"{name}: dosyalar arası tekrar"] = n_before - len(d)
        cnt = d["etype"].value_counts()
        for t in PLOVER + sorted(set(cnt.index) - set(PLOVER)):
            rows.append({"variant": name, "aciklama": labels[name], "etype": t,
                         "n": int(cnt.get(t, 0)), "share": cnt.get(t, 0) / max(len(d), 1)})
    wt = sum(world.values())
    for t in PLOVER + sorted(set(world) - set(PLOVER)):
        rows.append({"variant": "W_dunya_filtresiz", "aciklama": "tüm dünya, filtresiz (referans)",
                     "etype": t, "n": world.get(t, 0), "share": world.get(t, 0) / max(wt, 1)})
    res = pd.DataFrame(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "polecat_diagnostics.csv", index=False)
    pd.DataFrame([{"taraf": k[0], "birincil_sektor": k[1], "n": v} for k, v in sec.most_common()]) \
        .to_csv(out_dir / "polecat_sector_values.csv", index=False)

    print("\n=== Genel ===")
    for k, v in stats.items():
        print(f"  {k:40s} {v:,}")
    print("\n=== Dörtlü içindeki olay türleri: sayı (pay %) ===")
    tab = res.pivot_table(index="etype", columns="variant", values="n", aggfunc="sum").fillna(0)
    shr = res.pivot_table(index="etype", columns="variant", values="share", aggfunc="sum").fillna(0)
    tab = tab.reindex([t for t in PLOVER + sorted(set(tab.index) - set(PLOVER)) if t in tab.index])
    show = tab.astype(int).astype(str) + " (" + (100 * shr.reindex(tab.index)).round(1).astype(str) + ")"
    print(show.to_string())
    print("  " + "  ".join(f"{k}={labels.get(k, 'dünya referansı')}" for k in tab.columns))
    print("\n=== Dörtlü ikililerde birincil sektör değerleri (filtresiz, en sık 15) ===")
    for (side, val), n in sec.most_common(15):
        mark = "" if not S or set(val.split(",")) & set(S) else "   <- filtrede yok"
        print(f"  {side:4s} {val:25s} {n:>8,}{mark}")

    coop = lambda v: shr.reindex(COOP).get(v, pd.Series(0, index=COOP)).sum()
    if {"A_eski", "B_bolunmus_filtresiz"} <= set(shr.columns):
        a, b2 = coop("A_eski"), coop("B_bolunmus_filtresiz")
        print(f"\nİşbirliği türlerinin payı (agree+consult+support+cooperate+aid): "
              f"eski {100 * a:.1f}%  ->  filtresiz {100 * b2:.1f}%")
        if b2 > 2 * a + 0.05:
            print("SONUÇ: Eski ayrıştırma işbirliği olaylarını orantısız biçimde eliyor. "
                  "C ve D sütunlarına bakarak nedenin sektör filtresi mi, çok ülkeli alanlar mı "
                  "olduğunu görün; sonra config'te POLECAT_SECTOR_FIELD / POLECAT_STATE_SECTORS'ı ayarlayın.")
        else:
            print("SONUÇ: Filtre ve bölme tür dağılımını belirgin biçimde değiştirmiyor; düşük "
                  "işbirliği payı kaynağın kendisinden geliyor olabilir.")
    print(f"\nAyrıntı: {out_dir / 'polecat_diagnostics.csv'}, {out_dir / 'polecat_sector_values.csv'}")
    return res


if __name__ == "__main__":
    import config as _c
    ap = argparse.ArgumentParser(description="POLECAT tanı aracı")
    ap.add_argument("--diagnose", action="store_true", help="eski/yeni ayrıştırmayı karşılaştır")
    ap.add_argument("--start", type=int, default=max(_c.START_YEAR, 2018))
    ap.add_argument("--end", type=int, default=_c.END_YEAR)
    ap.add_argument("--online", action="store_true", help="eksik yıl dosyalarını Dataverse'ten indir")
    a = ap.parse_args()
    if a.diagnose:
        diagnose(list(range(a.start, a.end + 1)), offline=not a.online)
    else:
        ap.print_help()
