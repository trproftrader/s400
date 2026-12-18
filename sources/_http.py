"""Süre sınırlı, ilerleme gösteren HTTP istekleri ve basit önbellek yardımcıları."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

UA = {"User-Agent": "dyad-vector-research/0.1 (academic)"}


class SourceDown(Exception):
    """Kaynak art arda yanıt vermedi; kalan istekler denenmez."""


class Fetcher:
    """Bir kaynağa yapılan istekleri yönetir.

    - Her istek en çok max_seconds sürer (bağlantı + indirme toplamı); okuma zaman aşımı read_timeout.
    - Yavaş yanıt (okuma zaman aşımı) ya da 429 (hız sınırı) olursa bir kez yeniden dener.
    - Yalnızca bağlantı KURULAMAZSA (sunucu kapalı/ağ yok) art arda `trip` kezden sonra SourceDown atar.
      Yavaş ama çalışan bir sunucu devre kesiciyi tetiklemez.
    """

    def __init__(self, label: str, max_seconds: float = 120, read_timeout: float = 60, trip: int = 2):
        self.label, self.max_seconds, self.read_timeout, self.trip = label, max_seconds, read_timeout, trip
        self.down = 0

    def log(self, msg: str) -> None:
        print(f"  [{self.label}] {msg}", file=sys.stderr, flush=True)

    def get_json(self, url: str, params=None, headers=None, tag: str = ""):
        import requests

        if self.down >= self.trip:
            raise SourceDown(f"{self.label}: sunucuya art arda {self.down} kez bağlanılamadı; kalanlar atlandı")
        last_exc = None
        for attempt in (1, 2):
            t0 = time.time()
            try:
                with requests.get(url, params=params, headers={**UA, **(headers or {})},
                                  timeout=(10, self.read_timeout), stream=True) as r:
                    if r.status_code == 429:
                        wait = min(float(r.headers.get("Retry-After", 5) or 5), 15)
                        self.log(f"{tag}: hız sınırı (429), {wait:.0f} sn bekleniyor")
                        time.sleep(wait)
                        last_exc = RuntimeError("hız sınırı (429) sürüyor")
                        continue
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    chunks = []
                    for chunk in r.iter_content(1 << 16):
                        chunks.append(chunk)
                        if time.time() - t0 > self.max_seconds:
                            raise TimeoutError(f"{self.max_seconds:.0f} sn içinde tamamlanmadı")
                data = json.loads(b"".join(chunks).decode("utf-8"))
                self.down = 0
                self.log(f"{tag}: tamam ({time.time() - t0:.1f} sn)" + (" [2. deneme]" if attempt == 2 else ""))
                return data
            except (requests.ConnectTimeout, requests.ConnectionError) as exc:
                # requests, akış sırasındaki okuma zaman aşımını ConnectionError olarak bildirir
                if isinstance(exc, requests.ReadTimeout) or "Read timed out" in str(exc):
                    last_exc = exc
                    self.log(f"{tag}: yanıt gecikti ({time.time() - t0:.0f} sn)"
                             + ("; yeniden deneniyor" if attempt == 1 else ""))
                    continue
                self.down += 1
                self.log(f"{tag}: bağlanılamadı ({exc.__class__.__name__})")
                raise
            except (requests.ReadTimeout, TimeoutError) as exc:
                last_exc = exc
                self.log(f"{tag}: yanıt gecikti ({time.time() - t0:.0f} sn)"
                         + ("; yeniden deneniyor" if attempt == 1 else ""))
        raise last_exc


def fresh(path: Path, max_age_days: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400


def newest(paths) -> Path | None:
    paths = [p for p in paths if p.exists()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None
