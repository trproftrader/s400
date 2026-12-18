"""ABD Kongresi'nde Türkiye ile ilgili yasa tasarıları ve kararlar (congress.gov API v3).

Amaç: modelin p parametresi (ABD'nin ödül verme olasılığı) için kesintisiz, birincil kaynaklı bir gösterge.
Kongre'de Türkiye'ye karşı kısıtlayıcı tasarıların sayısı ve destek genişliği (eş sponsor sayısı),
yürütme ödül verse bile Kongre'nin onu engelleme riskini ölçer.

Erişim: ücretsiz api.data.gov anahtarı gerekir (https://api.congress.gov/sign-up/).
    Anahtar: ortam değişkeni CONGRESS_API_KEY ya da config.CONGRESS_API_KEY.
    Hız sınırı saatte 5000 istek; ilk tam çekim yaklaşık 700 istek, sonrakiler önbellekten.

Yöntem (tekrarlanabilir, belgeli):
 1. Her Kongre dönemi için bütün tasarı ve kararların listesi çekilir (başlık düzeyi).
 2. Aday: başlıkta Türkiye ile ilgili bir anahtar sözcük geçenler (CANDIDATE).
 3. Doğrulama: her aday için tasarı ayrıntısı ve CRS konu terimleri çekilir. Tasarı, başlığı doğrudan
    Türkiye'yi anıyorsa (STRONG) ya da CRS 'Turkey' konu terimini atamışsa tutulur.
 4. Sınıflama: başlıktaki kurallarla restrictive / supportive / neutral; başlıkta iki yön birden varsa
    'mixed', başlık Türkiye'yi doğrudan anmıyorsa 'review'. Bu ikisi sayımlara girmez. Elle düzeltmeler
    data/raw/congress/class_overrides.csv (bill_id, class, note) dosyasından okunur ve her zaman önceliklidir.
 5. Yıl = tasarının sunulduğu yıl (introducedDate).

Önbellek: data/raw/congress/list_<congress>.json (geçmiş dönemler kalıcı, içinde bulunulan dönem
config.MODEL_CACHE_DAYS gün), details.jsonl (tasarı başına bir kez).

Çıktılar:
  bills  : bill_id, congress, type, number, introduced, year, title, policy_area, turkey_subject,
           cosponsors, sponsor_party, class_auto, class_final
  yearly : year, n_turkey_bills, n_restrictive, n_supportive, restrictive_weight, supportive_weight
           (weight = Σ log(1 + eş sponsor) + 1: geniş destekli tasarı daha ağır basar)
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd

import config
from common import RAW, MissingData
from ._http import Fetcher, SourceDown, fresh

API = "https://api.congress.gov/v3"
FIRST_CONGRESS = 111   # CRS konu terimleri 111. dönemden (2009) beri tutarlı atanıyor

STRONG = re.compile(r"turk(ey|ish|iye)|türkiye|erdo[gğ]an|halkbank|s-400", re.I)
CANDIDATE = re.compile(STRONG.pattern + r"|armenian genocide|cyprus|eastern mediterranean|kurd|"
                                        r"g[uü]len|aegean|incirlik", re.I)
RESTRICTIVE = re.compile(
    r"sanction|prohibit|restrict|limit|block|disapprov|suspend|halt|withhold|accountab|condemn|"
    r"genocide|repression|human rights|aggression|invasion|occupation|terror|detain|detention|"
    r"wrongful|caatsa|s-400|halkbank|counter(ing)?|concern|threat|violat|persecut|deplor|"
    r"religious freedom|press freedom|political prisoner", re.I)
SUPPORTIVE = re.compile(
    r"commend|celebrat|recogni[sz]ing the (importance|partnership)|earthquake|relief|"
    r"partnership|alliance|strategic|strengthen|cooperation|free trade|trade agreement|"
    r"enhancement|friendship|support(ing)? (the )?(sale|transfer)|reaffirm|solidarity|condolence|"
    r"congratulat", re.I)
# Teröre karşı kınama Türkiye ile dayanışmadır, Türkiye'ye karşı değil
SOLIDARITY = re.compile(r"condemn\w* (the )?(pkk|kurdistan workers|terrorist attack)", re.I)
# Türkiye ile ilgisiz eşadlılar (yaban hindisi, yer adları) ve Osmanlı'ya tarihsel atıflar
NOT_TURKEY = re.compile(r"wild turkey|osceola turkey|turkey run|turkey day|ottoman empire", re.I)
COLS_BILLS = ["bill_id", "congress", "type", "number", "introduced", "year", "title", "policy_area",
              "turkey_subject", "cosponsors", "sponsor_party", "class_auto", "class_final"]


def congress_of(year: int) -> int:
    return (year - 1789) // 2 + 1


def _key() -> str:
    key = os.environ.get("CONGRESS_API_KEY") or getattr(config, "CONGRESS_API_KEY", "")
    if not key:
        raise MissingData("congress.gov API anahtarı yok. https://api.congress.gov/sign-up/ adresinden ücretsiz "
                          "alıp config.py'ye CONGRESS_API_KEY = \"...\" olarak ekleyin ya da ortam değişkeni verin")
    return key


def classify(title: str) -> str:
    if SOLIDARITY.search(title):
        return "supportive"
    r, s = bool(RESTRICTIVE.search(title)), bool(SUPPORTIVE.search(title))
    if r and not s:
        return "restrictive"
    if s and not r:
        return "supportive"
    return "neutral" if not r else "mixed"


def _list(fetch, key, congress, raw_dir, refresh, offline, current) -> list[dict]:
    path = Path(raw_dir) / "congress" / f"list_{congress}.json"
    max_age = getattr(config, "MODEL_CACHE_DAYS", 30) if congress >= current else 10 ** 6
    if path.exists() and (offline or (fresh(path, max_age) and not refresh)):
        return json.loads(path.read_text())
    if offline:
        return []
    bills, offset, total = [], 0, None
    while total is None or offset < total:
        js = fetch.get_json(f"{API}/bill/{congress}", tag=f"{congress}. dönem liste {offset}",
                            params={"api_key": key, "format": "json", "limit": 250, "offset": offset})
        page = js.get("bills") or []
        total = (js.get("pagination") or {}).get("count", 0)
        bills += [{k: b.get(k) for k in ("congress", "type", "number", "title")} for b in page]
        if not page:
            break
        offset += len(page)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bills))
    return bills


def _details(fetch, key, cands, raw_dir, offline) -> dict:
    path = Path(raw_dir) / "congress" / "details.jsonl"
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                cache[d["bill_id"]] = d
    todo = [b for b in cands if b["bill_id"] not in cache]
    if todo and not offline:
        with path.open("a") as fh:
            for n, b in enumerate(todo, 1):
                base = f"{API}/bill/{b['congress']}/{b['type'].lower()}/{b['number']}"
                p = {"api_key": key, "format": "json"}
                det = fetch.get_json(base, params=p, tag=f"ayrıntı {n}/{len(todo)} {b['bill_id']}").get("bill", {})
                sub = fetch.get_json(base + "/subjects", params=p, tag=f"konular {b['bill_id']}").get("subjects", {})
                names = [s.get("name", "") for s in (sub.get("legislativeSubjects") or [])]
                spons = det.get("sponsors") or [{}]
                d = {"bill_id": b["bill_id"], "introduced": det.get("introducedDate"),
                     "policy_area": (det.get("policyArea") or {}).get("name", ""),
                     "subjects": names, "cosponsors": (det.get("cosponsors") or {}).get("count", 0),
                     "sponsor_party": spons[0].get("party", "")}
                cache[d["bill_id"]] = d
                fh.write(json.dumps(d) + "\n")
                fh.flush()
    return cache


def load(years, raw_dir=RAW, offline=False, refresh=False) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    key = "" if offline else _key()
    fetch = Fetcher("congress", max_seconds=120, read_timeout=60)
    current = congress_of(date.today().year)
    first = max(FIRST_CONGRESS, congress_of(min(years)))
    notes, allbills, done = [], [], []
    for c in range(first, congress_of(max(years)) + 1):
        try:
            got = _list(fetch, key, c, raw_dir, refresh, offline, current)
        except SourceDown as exc:
            notes.append(str(exc))
            break
        if not got:
            notes.append(f"{c}. dönem listesi yok (offline ve önbellek yok)")
            continue
        done.append(c)
        allbills += got
    if not allbills:
        raise MissingData("congress.gov'dan hiç tasarı listesi alınamadı")
    cands = []
    for b in allbills:
        t = b.get("title") or ""
        if b.get("type") and b.get("number") and CANDIDATE.search(t):
            b = dict(b, bill_id=f"{b['congress']}-{b['type'].upper()}-{b['number']}", title=t)
            cands.append(b)
    det = _details(fetch, key, cands, raw_dir, offline)

    over_path = Path(raw_dir) / "congress" / "class_overrides.csv"
    if not over_path.exists():
        over_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["bill_id", "class", "note"]).to_csv(over_path, index=False)
    over = pd.read_csv(over_path, dtype=str).fillna("")
    over = dict(zip(over["bill_id"], over["class"].str.strip().str.lower()))

    rows, dropped = [], 0
    for b in cands:
        d = det.get(b["bill_id"])
        if not d or not d.get("introduced"):
            continue
        tsub = "Turkey" in d["subjects"]
        if NOT_TURKEY.search(b["title"]) and not tsub:
            dropped += 1
            continue
        if not (STRONG.search(b["title"]) or tsub):
            dropped += 1
            continue
        # Başlığı Türkiye'yi doğrudan anmayan tasarıların yönü başlıktan okunamaz (ör. Doğu Akdeniz
        # Güvenlik ve Enerji Ortaklığı Yasası Türkiye'ye kısıtlayıcıdır): elle sınıflanmalı
        auto = classify(b["title"]) if STRONG.search(b["title"]) else "review"
        rows.append({"bill_id": b["bill_id"], "congress": b["congress"], "type": b["type"].upper(),
                     "number": b["number"], "introduced": d["introduced"], "year": int(d["introduced"][:4]),
                     "title": b["title"], "policy_area": d["policy_area"], "turkey_subject": tsub,
                     "cosponsors": int(d["cosponsors"] or 0), "sponsor_party": d["sponsor_party"],
                     "class_auto": auto, "class_final": over.get(b["bill_id"], auto)})
    bills = pd.DataFrame(rows, columns=COLS_BILLS).sort_values(["introduced", "bill_id"])
    bills = bills[bills["year"].between(min(years), max(years))]
    notes.append(f"{len(allbills)} tasarı tarandı; {len(cands)} aday, {len(bills)} Türkiye tasarısı "
                 f"({dropped} aday Türkiye konusu olmadığı için elendi); "
                 f"elle sınıflanması gereken: {int(bills['class_final'].isin(['mixed', 'review']).sum())} tasarı "
                 "('mixed' ya da 'review'; class_overrides.csv'ye bill_id, class yazın)")
    if len(over):
        notes.append(f"{len(over)} elle sınıflama uygulandı")

    w = bills.assign(weight=1 + bills["cosponsors"].map(lambda n: math.log1p(n)))
    # Yalnızca listesi eksiksiz çekilen dönemlerin yılları sıfırla doldurulur (eksik ≠ sıfır)
    covered = sorted({y for c in done for y in (1789 + 2 * (c - 1), 1790 + 2 * (c - 1))
                      if min(years) <= y <= max(years)})
    bills = bills[bills["year"].isin(covered)]
    w = w[w["year"].isin(covered)]
    span = covered
    yearly = pd.DataFrame({
        "n_turkey_bills": w.groupby("year").size(),
        "n_restrictive": w[w["class_final"] == "restrictive"].groupby("year").size(),
        "n_supportive": w[w["class_final"] == "supportive"].groupby("year").size(),
        "restrictive_weight": w[w["class_final"] == "restrictive"].groupby("year")["weight"].sum(),
        "supportive_weight": w[w["class_final"] == "supportive"].groupby("year")["weight"].sum(),
    }).reindex(span).fillna(0).rename_axis("year").reset_index()
    return bills, yearly, notes
