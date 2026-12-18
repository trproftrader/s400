"""Her modül şu imzayı sağlar:

    load(years, raw_dir=RAW, offline=False) -> pd.DataFrame  (uzun format: year, src, tgt, feature, value)

Ham veri yoksa common.MissingData atılır ve mesajında ne yapılacağı yazar.
Modüller tembel (lazy) yüklenir; böylece `python -m sources.<modül>` uyarı vermez.
"""
import importlib
from collections.abc import Mapping

_NAMES = ("atop", "sipri", "imf_trade", "comtrade_energy", "unvotes", "polecat")


class _LazyRegistry(Mapping):
    def __getitem__(self, key):
        if key not in _NAMES:
            raise KeyError(key)
        return importlib.import_module(f"{__name__}.{key}")

    def __iter__(self):
        return iter(_NAMES)

    def __len__(self):
        return len(_NAMES)


REGISTRY = _LazyRegistry()
