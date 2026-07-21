"""Reproduce the combination tables published in Multi-Factor Model Combination.pdf.

Builds the engineered feature store CTA_Multi_Factor.py expects (the `to_hdf`
line in CTA_Factor_2.basic_features is commented out), then runs the same
combination ranking for k = 2..5. No GP mining is involved: the five alphas are
hard-coded in CTA_Multi_Factor.GA_factors.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from CTA_Factor_2 import basic_features
from CTA_Multi_Factor import GA_factors, multi_factor_signal
from Data import DataLoader

SYMBOL = "ETHUSDT"

if __name__ == "__main__":
    df_kline = basic_features(DataLoader().load_data(SYMBOL))
    df_kline.to_hdf(f"{SYMBOL}_Kline_FE.h5", "df", mode="w", complevel=9, complib="blosc")
    print(f"feature store: {df_kline.shape[0]} rows x {df_kline.shape[1]} cols")

    df = GA_factors(pd.DataFrame(pd.read_hdf(f"{SYMBOL}_Kline_FE.h5", key="df", mode="r")))
    df.loc[:, "y"] = np.log(df["Close"] / df["Close"].shift(1)).shift(-1)
    df["bin"] = (df["y"] > 0).astype(int)

    test_data = df.iloc[int(len(df) * 0.7):].copy()
    test_data.dropna(inplace=True)
    print(f"test split: {len(test_data)} rows  {test_data.index[0]} -> {test_data.index[-1]}")

    for k in (2, 3, 4, 5):
        print(f"\n===== {k}-factor combinations =====")
        multi_factor_signal(test_data, k)
