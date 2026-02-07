import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import math


class DataLoader:

    def __init__(self):
        ""

    def load_data(self, Symb):

        # 数据集
        df_kline = pd.read_hdf('/Users/austin/BN_hdf_Kline/' + Symb + '/' + f'BN_Perp_{Symb}_1min_OHLCV_2022_202510.h5', key="df", mode="r")
        df_kline = pd.DataFrame(df_kline)
        df_kline = (df_kline.resample('30min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum', 'quote_volume': 'sum', 'taker_buy_volume': 'sum', 'taker_buy_quote_volume': 'sum'}))
        df_kline.rename(columns={f'close': "Close", f'high': "High", f'low': "Low", f'open': "Open", f'volume': "Volume"}, inplace=True)
       # df_kline.drop(['open_time', 'ignore'], axis=1, inplace=True)

        df_metrics = pd.read_hdf('/Users/austin/BN_hdf_Metrics/' + Symb + '/' + f'BN_Perp_{Symb}_5min_Metrics_2022_202510.h5',key="df", mode="r")
        df_metrics = pd.DataFrame(df_metrics)
        df_metrics = df_metrics.drop('symbol', axis=1)

        df_metrics.rename(
            columns={'sum_open_interest': 'oi', 'sum_open_interest_value': 'oi_value',
                     'count_long_short_ratio': 'global_ls_ratio',
                     'count_toptrader_long_short_ratio': 'toptrader_lsr_account',
                     'sum_toptrader_long_short_ratio': 'toptrader_lsr_position',
                     'sum_taker_long_short_vol_ratio': 'sum_taker_long_short_vol_ratio'}, inplace=True)
        df_metrics = df_metrics.resample('30min').last()
        df_kline = pd.merge(df_kline, df_metrics, how='left', left_index=True, right_index=True)

        df_kline.dropna(inplace=True)
        df_kline = df_kline.apply(pd.to_numeric)

        bt_start = pd.to_datetime('20230101', format='%Y%m%d')
        df_kline = df_kline[bt_start:]

        nasum =  df_kline[df_kline['oi_value'] == 0]
        df_kline['oi_value'] = df_kline['oi_value'].replace(0, np.nan).ffill()
        df_kline['oi'] = df_kline['oi'].replace(0, np.nan).ffill()
        nasum_2 = df_kline[df_kline['oi_value'] == 0]

        return df_kline