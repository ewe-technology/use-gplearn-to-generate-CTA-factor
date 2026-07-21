"""Locations of the Binance perpetual HDF5 stores the crypto pipeline reads.

The paths used to be hard-coded to one machine's home directory, so the crypto
entrypoints could only run there. Override with environment variables:

    BN_HDF_ROOT           directory holding BN_hdf_Kline/ and BN_hdf_Metrics/
    BN_DATA_SUFFIX        data-vintage suffix embedded in every store's filename
    BN_START_DATE_PICKLE  full path to the listing-date pickle, when it does not
                          sit directly under BN_HDF_ROOT

The stores themselves are produced by the CTA_BT repo's download and conversion
scripts.
"""

from __future__ import annotations

import os
from pathlib import Path

BN_HDF_ROOT = Path(os.environ.get("BN_HDF_ROOT", "/Users/austin"))
BN_DATA_SUFFIX = os.environ.get("BN_DATA_SUFFIX", "2022_202510")

START_DATE_PICKLE = Path(
    os.environ.get(
        "BN_START_DATE_PICKLE",
        BN_HDF_ROOT / f"BN_Perp_Start_Date_{BN_DATA_SUFFIX}.pickle",
    )
)


def kline_hdf_path(symbol: str) -> Path:
    """Return the 1-minute OHLCV store for ``symbol``."""
    return (
        BN_HDF_ROOT
        / "BN_hdf_Kline"
        / symbol
        / f"BN_Perp_{symbol}_1min_OHLCV_{BN_DATA_SUFFIX}.h5"
    )


def metrics_hdf_path(symbol: str) -> Path:
    """Return the 5-minute futures-metrics store for ``symbol``."""
    return (
        BN_HDF_ROOT
        / "BN_hdf_Metrics"
        / symbol
        / f"BN_Perp_{symbol}_5min_Metrics_{BN_DATA_SUFFIX}.h5"
    )


def list_symbols() -> list[str]:
    """List symbols that have a kline store, sorted, hidden entries skipped.

    Replaces ``sorted(os.listdir(...))[2:]``, which silently dropped real
    symbols whenever the number of leading hidden entries differed.
    """
    kline_root = BN_HDF_ROOT / "BN_hdf_Kline"
    if not kline_root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in kline_root.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    )
