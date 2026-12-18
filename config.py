"""Kullanıcı ayarları. Çoğu zaman sadece bu dosyayı değiştirmeniz yeterli."""

# Varsayılan yıl aralığı (build_vector.py --start/--end ile değiştirilebilir)
START_YEAR = 2010
END_YEAR = 2025

# Harvard Dataverse kalıcı kimlikleri
UNVOTES_PID = "hdl:1902.1/12379"          # Voeten / Bailey-Strezhnev-Voeten BM oylama verisi
POLECAT_PID = "doi:10.7910/DVN/AJGVIT"    # POLECAT olay verisi (2018-)

# IMF SDMX 3.0 API (ücretsiz, anahtar gerektirmez)
IMF_BASE = "https://api.imf.org/external/sdmx/3.0"      # yapı (describe) için
IMF_BASE_21 = "https://api.imf.org/external/sdmx/2.1"   # veri için: yıl filtresi burada çalışıyor
IMF_AGENCY = "IMF.STA"
IMF_DATAFLOW = "IMTS"
# Boyut ve kod adları ilk çalıştırmada doğrulanmalı:  python -m sources.imf_trade --describe
IMF_DIMS = {
    "reporter": "COUNTRY",
    "partner": "COUNTERPART_COUNTRY",
    "indicator": "INDICATOR",
    "freq": "FREQUENCY",
}
IMF_CODES = {
    "exports": "XG_FOB_USD",   # mal ihracatı, FOB, ABD doları  (doğrulayın)
    "imports": "MG_CIF_USD",   # mal ithalatı, CIF, ABD doları  (doğrulayın)
    "world": "G001",           # dünya toplamı karşı taraf kodu (doğrulayın)
    "annual": "A",
}

# Ticaret verisinde güvenilir raporlayıcılar (ayna istatistiği analizine dayanır, Aralık 2026):
#   - İran'ın ihracatı her yıl karşı ülke ithalatı / 1.06 olarak türetilmiş; ithalat beyanı tutarsız.
#   - Rusya'nın 2022-2023 rakamları, 2021 oranı sabit tutularak karşı ülke verisinden türetilmiş.
# Değer: o yıla kadar (dahil) güvenilir; None = hiçbir yıl güvenilir sayılmaz.
TRADE_RELIABLE_UNTIL = {"USA": 9999, "TUR": 9999, "RUS": 2021, "IRN": None}
TRADE_CIF_FACTOR = 1.06   # IMF'nin FOB -> CIF dönüşümünde kullandığı standart katsayı

# UN Comtrade: anahtar yoksa sınırlı "public preview" uç noktası kullanılır.
# Ücretsiz anahtar için: comtradeplus.un.org  -> ortam değişkeni COMTRADE_KEY
COMTRADE_HS = "27"   # HS 27: mineral yakıtlar, petrol, gaz

# POLECAT: yalnızca devletlerarası olaylar. "Recipient Country" çoğu zaman bireylerin uyruğudur
# (ör. göçmen gözaltıları); bu yüzden iki tarafın da devlet aktörü olduğu olaylar sayılır.
# None yaparsanız filtre kapanır. Sektör kodları: GOV hükümet, MIL ordu, LEG yasama.
POLECAT_STATE_SECTORS = ["GOV", "MIL", "LEG"]
# Sektör filtresi nereye uygulanır: "primary" = yalnızca birincil sektör (eski davranış),
# "any" = aktörün sektör listesinden herhangi biri eşleşirse. Tanı modunun önerisine göre seçin:
#   python -m sources.polecat --diagnose --start 2018 --end 2019
POLECAT_SECTOR_FIELD = "primary"
# "Russia;Iran" gibi çok ülkeli alanları ayrı ikililere böl (False = eski davranış: olay düşer)
POLECAT_SPLIT_MULTI = True
# Yumuşatma: pay = (sayı + alfa * yıllık genel pay) / (n + alfa). 0 = kapalı.
# *_share sütunları her zaman HAM paydır; alfa > 0 ise yumuşatılmışlar *_sshare adıyla eklenir.
POLECAT_SMOOTHING_ALPHA = 10

# Bir kaynağın sütun adları beklenenden farklıysa buradan elle eşleyin.
# Örnek: COLUMN_OVERRIDES["polecat"] = {"src": "Actor Country", "tgt": "Recipient Country"}
COLUMN_OVERRIDES: dict[str, dict[str, str]] = {}

# ============================================================ oyun modeli verileri
# collect_model_data.py bu ayarları kullanır. Ayrıntı: o dosyanın başındaki açıklama.
MODEL_START_YEAR = 2000
# İndirilen veriler bu kadar gün yeniden indirilmez (--refresh ile zorlanır)
MODEL_CACHE_DAYS = 30

# Dünya Bankası WDI göstergeleri (ülke-yıl, anahtar gerektirmez). Askeri harcama serileri SIPRI kaynaklıdır.
WDI_INDICATORS = {
    "FI.RES.TOTL.MO": "Rezervler (ithalat ayı cinsinden)",
    "FI.RES.TOTL.CD": "Toplam rezervler, altın dahil (cari ABD $)",
    "FP.CPI.TOTL.ZG": "TÜFE enflasyonu (yıllık %)",
    "BN.CAB.XOKA.GD.ZS": "Cari işlemler dengesi (GSYH %)",
    "NY.GDP.MKTP.CD": "GSYH (cari ABD $)",
    "NY.GDP.MKTP.KD.ZG": "GSYH büyümesi (yıllık %)",
    "TM.VAL.FUEL.ZS.UN": "Yakıt ithalatı (mal ithalatı %)",
    "MS.MIL.XPND.GD.ZS": "Askeri harcama (GSYH %)",
    "MS.MIL.XPND.CD": "Askeri harcama (cari ABD $)",
    # "DT.DOD.DECT.CD": dış borç stoku; Dünya Bankası borç veritabanı (IDS) çok yavaş yanıt veriyor
    #                   ve modelde kullanılmıyor. Gerekirse satırın başındaki # işaretini kaldırın.
}

# Comtrade doğal gaz kodları: 271121 boru hattı gazı (gaz hâlinde), 271111 LNG
GAS_HS_CODES = ["271121", "271111"]
# Raporlama artefaktı olduğu bilinen (tedarikçi, ithalatçı, başlangıç yılı) üçlüleri -> status = suspect
GAS_SUSPECT = [("IRN", "TUR", 2020)]

# Kronolojiden türetilen "rejimler": başlangıç ve bitiş olay kimlikleri (key_events.csv).
# Bitiş None ise rejim bugün de sürüyor sayılır. Değer = o yılın rejim altında geçen oranı (0-1).
MODEL_REGIMES = {
    "ru_sanctions_on_tur": {"start": "E02", "end": "E04", "src": "RUS", "tgt": "TUR"},
    "tur_s400_possession": {"start": "E10", "end": None, "src": "TUR", "tgt": "RUS"},
    "us_f35_exclusion":    {"start": "E11", "end": None, "src": "USA", "tgt": "TUR"},
    "us_caatsa_on_tur":    {"start": "E14", "end": None, "src": "USA", "tgt": "TUR"},
}
# Enerji (HS27) akışlarında bilinen raporlama artefaktları: (tedarikçi, ithalatçı, başlangıç yılı) -> suspect
ENERGY_SUSPECT = [("IRN", "TUR", 2020)]
