
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import pickle
import os, sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import optuna
from plotly.io import show
#import pandas_ta as pta
# import ta.trend
import talib as ta
import logging
import multiprocessing as mp

from concurrent.futures import ProcessPoolExecutor
import quantstats as qs
import seaborn as sns

from factors import *

# from weasyprint import HTML
#
# HTML('ETHUSDT_GLSR_Performance_report.html').write_pdf('ETHUSDT_GLSR_Performance_report.pdf')


pd.set_option('display.max_columns', None)

save_ = f'/Users/austin/'
base_url = '/Users/austin/BN_Kline/1min/'

save_output = '/Users/austin/Factor_Mining/HTML_Output/'

def setup_logger(name, log_file, level):
    """To setup as many loggers as you want"""

    formatter = logging.Formatter('%(asctime)s:%(name)s:%(levelname)s:%(message)s')

    #  handler = logging.FileHandler(log_file, mode='a')

    handler = logging.FileHandler(log_file, mode='w')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

def get_Month_Day():
    log_str = ''
    month = dt.datetime.now().month
    day = dt.datetime.now().day
    if month < 10:
        log_str += '0' + str(month)
    else:
        log_str += str(month)

    log_str += str(day)

    return log_str


class Backtesting_CTA_MF():

    def __init__(self, side):

        with open(save_ + 'BN_Perp_Start_Date_2022_202510.pickle', 'rb') as f:
            self.startDate = pickle.load(f)

        list_dir_ = sorted(os.listdir(base_url))
        self.list_dir_ = list_dir_[2:]

        # with open(save_ + 'BN_Select_Tkr.pickle', 'rb') as f:
        #     self.list_dir_ = pickle.load(f)

        self._side = side
        # self.bt_start = pd.to_datetime('20251023', format='%Y%m%d')
        self.bt_start = pd.to_datetime('20251125', format='%Y%m%d')
        self.bt_end = None
        self.calib_end = self.bt_start
        self.calib_start = self.calib_end - dt.timedelta(days=120)
        self.df_kline = {}
        for symb in self.list_dir_[1:]:
            self.df_kline[symb] = None
        self.df_metrics = {}
        for symb in self.list_dir_[1:]:
            self.df_metrics[symb] = None
        self.df_oi_kline = {}
        for symb in self.list_dir_[1:]:
            self.df_oi_kline[symb] = None
        self.df_glsr_kline = {}
        for symb in self.list_dir_[1:]:
            self.df_glsr_kline[symb] = None


        '''Record'''
        self.calib_best_params_pnl = None
        self.calib_best_params = None
        self.params_std = {}

        self.calib_df_cum_ret = None
        self.calib_df_win_rt = None
        self.calib_df_sp = None

        self.df_bt_indiv_pnl = None
        self.df_port_pnl = None

        self.oos_bt_indiv_pnl = {}


        self.IS_bt = []
        self.OOS_bt = []

        self.T_cost = 0.04 / 100 * 2
        self.use_atr = True
        self.atr_times = 5
       # self.atr_times = 1.5
       # self.atr_times = 10
        self.atr_tp_times = 1.0

    def _init(self):

        for symb in self.list_dir_[1:]:
            self.df_kline[symb] = None
        for symb in self.list_dir_[1:]:
            self.df_metrics[symb] = None
        for symb in self.list_dir_[1:]:
            self.df_oi_kline[symb] = None
        for symb in self.list_dir_[1:]:
            self.df_glsr_kline[symb] = None

        self.calib_best_params_pnl = pd.DataFrame()
        self.calib_best_params = {}
        for symb in self.list_dir_:
            self.calib_best_params[symb] = {}
        for symb in self.list_dir_:
            self.params_std[symb] = None

        self.calib_df_cum_ret = pd.DataFrame(index=self.list_dir_, columns=['Cum_ret'])
        self.calib_df_win_rt = pd.DataFrame(index=self.list_dir_, columns=['win'])
        self.calib_df_sp = pd.DataFrame(index=self.list_dir_, columns=['sp'])
        self.calib_df_cum_ret['Cum_ret'] = -np.inf
        self.calib_df_win_rt['win'] = -np.inf
        self.calib_df_sp['sp'] = -np.inf

        self.df_bt_indiv_pnl = pd.DataFrame()

    def init_log(self):

        log_str = get_Month_Day()

        self._logger = setup_logger('BN_TLSR_BT_v2', f'BN_TLSR_BT_v2_{self._side}_ErrorLog_{log_str}.log', logging.INFO)
        self._logger.info(f"Right now: {dt.datetime.now()}. The logs have been created.")

    def ema_atr(self, values, n):
        """
        EMA's ATR
        """
        return values.ewm(alpha=2 / (n + 1), adjust=False).mean()

    def atr(self, df, n=5):
        data = df.copy()
        high = data['high']
        low = data['low']
        close = data['close']
        data['tr0'] = abs(high - low)
        data['tr1'] = abs(high - close.shift())
        data['tr2'] = abs(low - close.shift())
        tr = data[['tr0', 'tr1', 'tr2']].max(axis=1)
        atr = self.ema_atr(tr, n)
        return atr

    def efficiency_ratio(self, close_series, period=14):
        """
        Calculates Kaufman's Efficiency Ratio (ER).

        Formula:
            ER = Net_Price_Change / Sum_of_Absolute_Price_Changes

        Args:
            close_series (pd.Series): Series of closing prices.
            period (int): The lookback window.

        Returns:
            pd.Series: ER values bounded between 0.0 (inefficient) and 1.0 (efficient).
        """
        # 1. Calculate the 'Signal' (Net Change over the period)
        # Absolute difference between Price_now and Price_N_periods_ago
        change = close_series.diff(period).abs()

        # 2. Calculate the 'Noise' (Sum of individual changes)
        # Absolute difference between Price_now and Price_prev (1-period change)
        volatility = close_series.diff(1).abs()
        # Sum these 1-period changes over the lookback window
        sum_of_changes = volatility.rolling(window=period).sum()

        # 3. Calculate ER
        er = change / sum_of_changes

        return er

    def objective_2(self, Symb, a_rng, b_rng):

        try:

            ma_len = 6
            # bb_p1 = 1.6
            bb_p1 = 1.5

            oi_ma = 24 * 1 * 2
            window = 24 * 1 * 2

            sl_pct = 0.05
            tp_times = 2.5
            tp_pct = sl_pct * tp_times

            entry_thres = 0.2
            exit_thres = 1.7

            df_calib = self.df_kline[Symb][self.calib_start:self.calib_end]
            df_symb = df_calib[['close', 'high', 'low', 'open', 'volume', 'quote_volume', 'taker_buy_volume', 'taker_buy_quote_volume']]
            df_symb = (df_symb.resample('30min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum', 'quote_volume': 'sum', 'taker_buy_volume': 'sum', 'taker_buy_quote_volume': 'sum'}))
           # df_symb.rename(columns={f'close': "Close", f'high': "High", f'low': "Low", f'open': "Open", f'volume': "Volume", f'quote_volume': "quote_volume", f'taker_buy_volume': "taker_buy_volume", f'taker_buy_quote_volume': "taker_buy_quote_volume"}, inplace=True)
            df_symb.dropna(inplace=True)

            df_calib_metrics = self.df_metrics[Symb][self.calib_start:self.calib_end]
            df_calib_metrics = df_calib_metrics.drop('symbol', axis=1)
            df_calib_metrics.rename(
                columns={'sum_open_interest': 'oi', 'sum_open_interest_value': 'oi_value', 'count_long_short_ratio': 'global_ls_ratio',
                         'count_toptrader_long_short_ratio': 'toptrader_lsr_account',
                         'sum_toptrader_long_short_ratio': 'toptrader_lsr_position',
                         'sum_taker_long_short_vol_ratio': 'sum_taker_long_short_vol_ratio'}, inplace=True)

           # df_calib_metrics = df_calib_metrics.resample('30min', closed='right').last()
            df_calib_metrics = df_calib_metrics.resample('30min').last() # Resample the 5min metrics data
            df_symb = pd.merge(df_symb, df_calib_metrics, how='left', left_index=True, right_index=True)

            df_symb.dropna(inplace=True)
            df_symb = df_symb.apply(pd.to_numeric)

            '''Found 0 value in Open Interest, Use Foward Fill'''
            nasum = df_symb[df_symb['oi_value'] == 0]
            df_symb['oi_value'] = df_symb['oi_value'].replace(0, np.nan).ffill()
            df_symb['oi'] = df_symb['oi'].replace(0, np.nan).ffill()


            '''Generate Indicators'''

            df_symb['price_ma'] = ta.EMA(df_symb['close'], oi_ma)
            df_symb['MACD'], df_symb['MACD_signal'], df_symb['MACD_hist'] = ta.MACD(df_symb['close'],
                                                                                    fastperiod=12,
                                                                                    slowperiod=26,
                                                                                    signalperiod=9)
            df_symb['p_bb_u1'] = ta.EMA(df_symb['close'], ma_len) + bb_p1 * df_symb['close'].rolling(ma_len).std()
            df_symb['p_bb_d1'] = ta.EMA(df_symb['close'], ma_len) - bb_p1 * df_symb['close'].rolling(ma_len).std()


            df_symb['oi_bb_u1'] = ta.EMA(df_symb['oi'], oi_ma) + bb_p1 * df_symb['oi'].rolling(oi_ma).std()
            df_symb['oi_bb_d1'] = ta.EMA(df_symb['oi'], oi_ma) - bb_p1 * df_symb['oi'].rolling(oi_ma).std()
            df_symb['oi_ma'] = ta.EMA(df_symb['oi'], oi_ma)
            df_symb['oi_above_d1'] = np.where(df_symb['oi'] > df_symb['oi_bb_d1'], 1, 0)

            # Notional Z (How much Money is in the system?)
            df_symb['noi_mean'] = df_symb['oi_value'].rolling(window=oi_ma).mean()
            df_symb['noi_std'] = df_symb['oi_value'].rolling(window=oi_ma).std()
            df_symb['noi_z'] = (df_symb['oi_value'] - df_symb['noi_mean']) / df_symb['noi_std']
            # Token OI Z (How many People/Contracts are in the system?)
            df_symb['oi_mean'] = df_symb['oi'].rolling(window=oi_ma).mean()
            df_symb['oi_std'] = df_symb['oi'].rolling(window=oi_ma).std()
            df_symb['oi_z'] = (df_symb['oi'] - df_symb['oi_mean']) / df_symb['oi_std']

            # 2. THE FACTOR: Valuation Gap
            # Positive = Money is High, Participation is Low (Expensive/Hollow)
            # Negative = Money is Low, Participation is High (Cheap/Crowded)
            df_symb['val_gap'] = df_symb['noi_z'] - df_symb['oi_z']

            df_symb['ER'] = self.efficiency_ratio(df_symb['close'], period=24 * 1 * 2)

            df_symb['taker_sell_volume'] = df_symb['volume'] - df_symb['taker_buy_volume']
            df_symb['CVD'] = (df_symb['taker_buy_volume'] - df_symb['taker_sell_volume']).cumsum()

            '''Factor 1'''
            df_symb['alpha_1'] = ((-df_symb['oi_above_d1'] * (df_symb['CVD'] / df_symb['global_ls_ratio'])).diff() + 0.403) + df_symb['val_gap']

            '''Factor 2'''
            window = 24 * 1 * 2
            # 1. Pre-calculate the repeating term
            ranked_inv_lsr = (1 / df_symb['toptrader_lsr_account']).rolling(window).rank(pct=True)
            # 2. Calculate the factor
            df_symb['alpha_2'] = ranked_inv_lsr - (ranked_inv_lsr - df_symb['ER'].rolling(window).max()).rolling(window).max()
            df_symb['alpha_2'] = (df_symb['alpha_2'] - df_symb['alpha_2'].mean()) / df_symb['alpha_2'].std()

            '''Factor 3: Different, MDD huge'''
            window = 24 * 1 * 2
            df_symb['alpha_3'] = (df_symb['volume'].rolling(window).min() / df_symb['global_ls_ratio']).diff() / 1
            df_symb['alpha_3'] = (df_symb['alpha_3'] - df_symb['alpha_3'].mean()) / df_symb['alpha_3'].std()
            # df['alpha_3_sign'] = np.sign(df['alpha_3'])
            print(df_symb['alpha_3'].describe())


            '''Factor 4'''
            # Note: dividing by -0.520 is mathematically equivalent to multiplying by ~ -1.923
            df_symb['alpha_4'] = ((df_symb['taker_buy_volume'] * df_symb['oi_above_d1']) / (df_symb['volume'] * -0.520)) * df_symb['global_ls_ratio'].diff()
            df_symb['alpha_4'] = (df_symb['alpha_4'] - df_symb['alpha_4'].mean()) / df_symb['alpha_4'].std()

            '''Factor 5: Almost'''
            window = 24 * 1 * 2
            df_symb['alpha_5'] = df_symb['ER'].rolling(window=window).rank(pct=True) + df_symb['val_gap']

            df_symb['sig'] = df_symb['alpha_3']

           # df_symb['sig'] = 0.5 * df_symb['alpha_4'] + 0.5 * df_symb['alpha_2']
           # df_symb['sig'] = 0.33 * df_symb['alpha_2'] + 0.33 * df_symb['alpha_4'] + 0.33 * df_symb['alpha_5']
           # df_symb['sig'] = 0.25 * df_symb['alpha_2'] + 0.25 * df_symb['alpha_3'] + 0.25 * df_symb['alpha_4'] + 0.25 * df_symb['alpha_5']

            # df_symb['sig'] = (df_symb['sig'] - df_symb['sig'].mean()) / df_symb['sig'].std()
            # print(df_symb['sig'].describe())

            '''
            sns.histplot(df_symb['sig'], kde=True, color='skyblue', edgecolor='black')

            plt.title('Distribution of Alpha Factor')
            plt.xlabel('Factor Value')
            plt.ylabel('Frequency')
            plt.grid(axis='y', linestyle='--', alpha=0.7)

            # Show the plot
            plt.show()
            '''

           # df_symb['sig'] = np.sign(df_symb['alpha_2']) + np.sign(df_symb['alpha_3']) +  np.sign(df_symb['alpha_4']) + np.sign(df_symb['alpha_5'])


            df_symb['ls_ratio_ma'] = ta.EMA(df_symb['global_ls_ratio'], ma_len)

            # 1. Calculate Z-Scores (Standardizing the data)
            # How extreme is the Whale position compared to the last 'window' hours?
            whale_mean = df_symb['toptrader_lsr_position'].rolling(window=window).mean()
            whale_std = df_symb['toptrader_lsr_position'].rolling(window=window).std()
            df_symb['whale_z'] = (df_symb['toptrader_lsr_position'] - whale_mean) / whale_std

            # How extreme is the Retail position?
            retail_mean = df_symb['global_ls_ratio'].rolling(window=window).mean()
            retail_std = df_symb['global_ls_ratio'].rolling(window=window).std()
            df_symb['retail_z'] = (df_symb['global_ls_ratio'] - retail_mean) / retail_std

            # 2. Calculate the Divergence
            # We want Whales High (Positive) and Retail Low (Negative) for a BUY
            # Logic: Whale_Z - Retail_Z
            df_symb['raw_divergence'] = df_symb['whale_z'] - df_symb['retail_z']
            df_symb = df_symb.fillna(0)


            mean_ = df_symb['raw_divergence'].mean()
            std_ = df_symb['raw_divergence'].std()


            atr_ = self.atr(df_symb)
            df_symb['atr_'] = atr_
            df_symb['atr_sma'] = ta.SMA(df_symb['atr_'], 10)
            df_symb['volatility_active'] = df_symb['atr_'] > df_symb['atr_sma']  # True if market is moving


            # percent true range
            df_symb['tr_pct'] = pd.concat([
                ( df_symb['high'] -  df_symb['low']) /  df_symb['close'].shift(),
                abs( df_symb['high'] -  df_symb['close'].shift()) /  df_symb['close'].shift(),
                abs(df_symb['low'] - df_symb['close'].shift()) / df_symb['close'].shift()
            ], axis=1).max(axis=1)

            # ATR on percent
            df_symb['atr_pct'] = df_symb['tr_pct'].ewm(span=5, adjust=False).mean()

            '''Backtest Logic'''

            if self._side == 'LONG':

                long_entry_condition = (df_symb['sig'] >= entry_thres)
                long_exit_condition = (df_symb['sig'] <= - exit_thres)

                cond_oi = (df_symb['val_gap'] <= 1.5) & (df_symb['oi'] > df_symb['oi_bb_d1'])

                short_entry_condition = (df_symb['sig'] <= - entry_thres)
                short_exit_condition = (df_symb['sig'] >= exit_thres)

                df_symb['long_signal'] = 0
                df_symb.loc[long_entry_condition, 'long_signal'] = 1
                df_symb.loc[long_exit_condition, 'long_signal'] = -1

                df_symb['long_signal'] = df_symb['long_signal'].shift()
              #  df_symb['atr_'] = df_symb['atr_'].shift()
                df_symb['atr_pct'] = df_symb['atr_pct'].shift()
                df_symb['rel_pnl'] = 0
                trades_df = pd.DataFrame(columns=['open_dt', 'side', 'close_dt', 'pnl'])

                df_symb.dropna(inplace=True)
                posFlag = 0
                buyP = 0
                cur_atr = 0
                trades = None
                for index, row in df_symb[1:].iterrows():
                    if posFlag == 0:
                        if row['long_signal'] == 1:
                            buyP = row['open']
                            # cur_atr = row['atr_']
                            cur_atr = row['atr_pct']
                            posFlag = 1

                            trades = {'open_dt': index, 'side': 1}


                    elif posFlag == 1:

                        if row['long_signal'] == -1:
                                pnl = (row['open'] - buyP) / buyP - self.T_cost
                                df_symb.loc[index, 'rel_pnl'] =pnl
                                posFlag = 0
                                trades['close_dt'] = index
                                trades['pnl'] = pnl
                                trades_df.loc[len(trades_df)] = trades

                        else:

                            if self.use_atr == True:

                                '''Trigger stoploss first'''
                                if row['low'] < buyP * (1 - self.atr_times * cur_atr):
                                    sl_atr = buyP * (1 - self.atr_times * cur_atr)
                                    pnl = (sl_atr - buyP) / buyP - self.T_cost
                                    df_symb.loc[index, 'rel_pnl'] = pnl

                                    posFlag = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df.loc[len(trades_df)] = trades

                                elif row['high'] > buyP * (1 + self.atr_tp_times * self.atr_times * cur_atr):
                                    tp_atr = buyP * (1 + self.atr_tp_times * self.atr_times * cur_atr)
                                    pnl = (tp_atr - buyP) / buyP - self.T_cost
                                    df_symb.loc[index, 'rel_pnl'] = pnl

                                    posFlag = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df.loc[len(trades_df)] = trades

                            else:

                                '''Trigger stoploss first'''
                                if row['low'] < buyP * (1 - sl_pct):
                                    pnl = (buyP * (1 - sl_pct) - buyP) / buyP - self.T_cost
                                   # df_symb.loc[index, 'rel_pnl'] = pnl
                                    df_symb.loc[index, 'rel_pnl'] = - sl_pct - self.T_cost
                                    posFlag = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df.loc[len(trades_df)] = trades

                                elif row['high'] > buyP * (1 + tp_pct):
                                    pnl = (buyP * (1 + tp_pct) - buyP) / buyP - self.T_cost
                                    # df_symb.loc[index, 'rel_pnl'] = pnl
                                    df_symb.loc[index, 'rel_pnl'] = tp_pct - self.T_cost
                                    posFlag = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df.loc[len(trades_df)] = trades

                  #  print(index)

                # df_pnl_cum = (1 + df_symb['rel_pnl']).cumprod() - 1
                # f_ret = df_pnl_cum.iloc[-1]
                # df_pnl_cum.plot()
                # plt.show()

                df_symb['short_signal'] = 0
                df_symb.loc[short_entry_condition & cond_oi, 'short_signal'] = 1
                df_symb.loc[short_exit_condition, 'short_signal'] = -1

                df_symb['short_signal'] = df_symb['short_signal'].shift()
                df_symb['rel_pnl_2'] = 0
                trades_df_short = pd.DataFrame(columns=['open_dt', 'side', 'close_dt', 'pnl'])

                df_symb.dropna(inplace=True)
                posFlag_short = 0
                sellP = 0
                trades = None
                for index, row in df_symb[1:].iterrows():
                    if posFlag_short == 0:
                        if row['short_signal'] == 1:
                            sellP = row['open']
                            # cur_atr = row['atr_']
                            cur_atr = row['atr_pct']
                            posFlag_short = 1

                            trades = {'open_dt': index, 'side': -1}

                    elif posFlag_short == 1:

                        '''Trigger stoploss first'''
                        if row['short_signal'] == -1:
                                pnl = (sellP - row['open']) / row['open'] - self.T_cost
                                df_symb.loc[index, 'rel_pnl_2'] = pnl
                               # df_symb.loc[index, 'rel_pnl_2'] =  - sl_pct - self.T_cost
                                posFlag_short = 0
                                trades['close_dt'] = index
                                trades['pnl'] = pnl
                                trades_df_short.loc[len(trades_df_short)] = trades

                        else:

                            if self.use_atr == True:

                                '''Trigger stoploss first'''

                                if row['high'] > sellP * (1 + self.atr_times * cur_atr):

                                    sl_atr = sellP * (1 + self.atr_times * cur_atr)
                                    pnl = (sellP - sl_atr) / sl_atr - self.T_cost
                                    df_symb.loc[index, 'rel_pnl_2'] = pnl

                                    posFlag_short = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df_short.loc[len(trades_df_short)] = trades

                                elif row['low'] < sellP * (1 - self.atr_tp_times * self.atr_times * cur_atr):

                                    tp_atr = sellP * (1 - self.atr_tp_times * self.atr_times * cur_atr)
                                    pnl = (sellP - tp_atr) / tp_atr - self.T_cost
                                    df_symb.loc[index, 'rel_pnl_2'] = pnl

                                    posFlag_short = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df_short.loc[len(trades_df_short)] = trades

                            else:

                                if row['high'] > sellP * (1 + sl_pct):

                                    sl_ = sellP * (1 + sl_pct)
                                    pnl = (sellP - sl_) / sl_ - self.T_cost
                                    # df_symb.loc[index, 'rel_pnl_2'] = pnl
                                    df_symb.loc[index, 'rel_pnl_2'] = - sl_pct - self.T_cost
                                    posFlag_short = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df_short.loc[len(trades_df_short)] = trades

                                elif row['low'] < sellP * (1 - tp_pct):

                                    tp_ = sellP * (1 - tp_pct)
                                    pnl = (sellP - tp_) / tp_ - self.T_cost
                                   # df_symb.loc[index, 'rel_pnl_2'] = pnl
                                    df_symb.loc[index, 'rel_pnl_2'] = tp_pct - self.T_cost
                                    posFlag_short = 0
                                    trades['close_dt'] = index
                                    trades['pnl'] = pnl
                                    trades_df_short.loc[len(trades_df_short)] = trades


            '''Record Performance'''

            weights = np.array([1 / 2] * 2)
            weights = weights.T
            df_symb['rel_ret_port'] = df_symb[['rel_pnl', 'rel_pnl_2']] @ weights

            # df_symb['rel_ret_port'] = df_symb['rel_pnl'] + df_symb['rel_pnl_2']

            df_pnl_cum = (1 + df_symb['rel_ret_port']).cumprod() - 1
            f_ret = df_pnl_cum.iloc[-1]

            df_symb['bench_rets'] = df_symb['close'].pct_change()
            df_bench_daily = df_symb['bench_rets'].resample('1D').agg({'bench_rets': 'sum'})


            df_pnl_daily = df_symb['rel_ret_port'].resample('1D').agg({'rel_ret_port': 'sum'})
            sp_tmp = (np.mean(df_pnl_daily) / np.std(df_pnl_daily)) * np.sqrt(252)

            df_pnl_cum = (1 + df_symb['rel_ret_port']).cumprod() - 1
            f_ret = df_pnl_cum.iloc[-1]
            df_pnl_cum.plot()
            plt.show()
           # sys.exit()

          #  qs.plots.snapshot(df_pnl_daily['rel_ret_port'], title=f'{Symb}_Single_Factor_4_Performance', show=True)

            # with open(f"TLSR_BT_30min_{Symb}.pkl", 'wb') as f:
            #     pickle.dump(df_pnl_daily['rel_ret_port'], f)


           # qs.reports.html(df_pnl_daily['rel_ret_port'], benchmark = df_bench_daily, output= save_output + f'{Symb}_TLSR_NOI_Performance_report.html')
            qs.reports.html(df_pnl_daily['rel_ret_port'], output=save_output + f'{Symb}_Single_Factor_3_Performance_report.html')

            if df_pnl_cum.iloc[-1] > self.calib_df_cum_ret.loc[Symb, 'Cum_ret']:
           # if sp_tmp.iloc[-1] > self.calib_df_sp.loc[Symb, 'sp']:
                print("SP Updated!")
                self.calib_df_cum_ret.loc[Symb, 'Cum_ret'] = df_pnl_cum.iloc[-1]
                self.calib_df_sp.loc[Symb, 'sp'] = sp_tmp.iloc[-1]

                self.calib_best_params_pnl[Symb] = df_symb['rel_pnl'].copy()

            print(f"Calib Symb: {Symb}, rets: {f_ret}, SP: {sp_tmp}")

        except Exception as e:

            right_now = dt.datetime.now()
            self._logger.warning(f"{Symb} Error: {e}")
            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            self._logger.warning(f"{exc_type}, {fname}, {exc_tb.tb_lineno}")

    def calibration(self, Symb):

        try:

            if Symb in self.startDate:

                if self.startDate[Symb] < self.calib_end - dt.timedelta(days=60):

                    if self.df_kline[Symb] is None:

                        df_kline = pd.read_hdf('/Users/austin/BN_hdf_Kline/' + Symb + '/' + f'BN_Perp_{Symb}_1min_OHLCV_2022_202510.h5',key="df", mode="r")
                       # df_kline = df_kline.apply(pd.to_numeric)
                        self.df_kline[Symb] = df_kline

                        df_metrics = pd.read_hdf('/Users/austin/BN_hdf_Metrics/' + Symb + '/' + f'BN_Perp_{Symb}_5min_Metrics_2022_202510.h5',key="df", mode="r")
                       # df_kline = df_kline.apply(pd.to_numeric)
                        self.df_metrics[Symb] = df_metrics

                    self.objective_2(Symb, 5, 10)

                    return Symb, self.calib_df_cum_ret.loc[Symb, 'Cum_ret'], self.calib_df_sp.loc[Symb, 'sp']#, self.calib_best_params_pnl[Symb]

            else:
                print(f"Symb {Symb} not in startDate Dict")

        except Exception as e:

            right_now = dt.datetime.now()
            self._logger.warning(f"{Symb}: Error: {e}")
            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            self._logger.warning(f"{exc_type}, {fname}, {exc_tb.tb_lineno}")

    def backtesting_rolling(self):

        self.init_log()
        # bt_final = pd.to_datetime('20251031', format='%Y%m%d')
        bt_final = pd.to_datetime('20251130', format='%Y%m%d')

        if os.path.exists("oos_bt_indiv_pnl_15min_180_3_no_Opt.pkl"):
            with open('oos_bt_indiv_pnl_15min_180_3_no_Opt.pkl', 'rb') as f:
                self.oos_bt_indiv_pnl = pickle.load(f)
        else:

            # for _symb in self.list_dir_:
            #     try:
            #         df_first_symb = pd.read_hdf('/Users/austin/BN_hdf_Kline/' + _symb + '/' + f'BN_Perp_{_symb}_1min_OHLCV_202510.h5', key="df", mode="r")
            #         df_first_symb = (df_first_symb.resample('15min', label='right').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}))
            #         df_first_symb = df_first_symb[df_first_symb.index >= self.bt_start]
            #         # df_bt_pnl = pd.DataFrame(index = df_first_symb.index, columns=list_dir_[1:])
            #         self.oos_bt_indiv_pnl[_symb] = pd.DataFrame(index=df_first_symb.index, columns=['Ret'])
            #     except Exception as e:
            #         print(e)
            ""

        while self.bt_start + dt.timedelta(days=3) < bt_final:

            self._init()

            self.calib_end = self.bt_start
            # self.calib_start = self.calib_end - dt.timedelta(days=720)
            self.calib_start = self.calib_end - dt.timedelta(days=1058)
           # self.calib_start = self.calib_end - dt.timedelta(days=1000)

            results = []
            with ProcessPoolExecutor() as exe:

                # Maps the method 'cube' with a iterable
              #  results = exe.map(self.calibration, self.list_dir_)
                results = exe.map(self.calibration, ['ETHUSDT'])


            for r_ in results:
                if r_ is not None:
                    print("------RESULTS: ", r_)

                    Symb = r_[0]
                    best_ret = r_[1]
                    best_sp = r_[2]
                 #   df_symb_rel_pnl = r_[3]

                    self.calib_df_cum_ret.loc[Symb, 'Cum_ret'] = best_ret

                    self.calib_df_sp.loc[Symb, 'sp'] = best_sp
                 #   self.calib_best_params_pnl[Symb] = df_symb_rel_pnl
                else:
                    self._logger.warning(f"{r_} is None")
            break

if __name__ == '__main__':

  #  Backtesting_Sptrnd('LONG').initt()
    Backtesting_cta_mf = Backtesting_CTA_MF('LONG')
    Backtesting_cta_mf.backtesting_rolling()