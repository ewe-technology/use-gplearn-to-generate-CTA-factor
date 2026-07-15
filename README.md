# use-gplearn-to-generate-CTA-factor

This repo uses genetic programming (a locally modified [gplearn](./gplearn)) to mine trading factors. It contains two workstreams:

- **Crypto perp CTA multi-factor pipeline** (new): mine alpha factors on Binance USDT-M perpetual data with a backtest-driven fitness function, combine the mined alphas into composite signals, and validate them in a standalone walk-forward backtest with ATR risk management — `CTA_Factor_2.py` → `CTA_Multi_Factor.py` → `Multi_Factor_BT.py`.
- **Original demo**: time-series and cross-sectional factor mining on stock data (`timing_factor.py`, `stock_selection_factor.py`) — original docs kept in the second half of this README.

## Crypto perp CTA multi-factor pipeline

### Pipeline overview

```
CTA_Factor_2.py             CTA_Multi_Factor.py           Multi_Factor_BT.py
GP factor mining       -->  factor combination       -->  walk-forward validation
(SymbolicTransformer,       (sign-vote composites of      (event-driven, ATR SL/TP,
 fitness = backtest          the 5 mined alphas,           taker fees, QuantStats
 ann. return / max DD)       ranked by Sharpe)             HTML report)
```

### Data requirements

All scripts read local HDF5 stores of Binance USDT-M perpetual data (paths are hard-coded in `Data.py` / `Multi_Factor_BT.py` — edit them before running):

- **1-min OHLCV klines**: `BN_hdf_Kline/<SYMBOL>/BN_Perp_<SYMBOL>_1min_OHLCV_2022_202510.h5`
- **5-min futures metrics**: `BN_hdf_Metrics/<SYMBOL>/BN_Perp_<SYMBOL>_5min_Metrics_2022_202510.h5` — open interest (`oi`, `oi_value`), global long/short account ratio, top-trader long/short ratios (by account & by position), taker buy/sell volume ratio

`Data.py` (`DataLoader`) resamples both to **30-minute bars**, merges them, forward-fills zero open-interest prints, and keeps data from 2023-01-01 onward. Default symbol: `ETHUSDT`.

### 1. `CTA_Factor_2.py` — GP factor mining

Mines alpha factors with gplearn's `SymbolicTransformer` on top of engineered features.

- **Feature engineering** (`basic_features()`):
  - *Price*: EMA-6 divergence (`price_div`), `MACD_hist`, Kaufman Efficiency Ratio (`ER`, 48-bar);
  - *Open interest*: z-scores of OI notional (`noi_z`) and OI contracts (`oi_z`), their spread `val_gap` (valuation gap: money in vs. participation in), Bollinger regime gate `oi_above_d1`, `oi_div`;
  - *Order flow*: taker sell volume, cumulative volume delta (`CVD`).
- **Label**: `y = ln(Open[t+2] / Open[t+1])` — the next fully tradeable open-to-open return (signal at bar close, enter at next open).
- **Fitness**: every candidate program is run through the vectorized backtester (`SymbolicTestor`, based on `toolkit/backtest.py`): factor > 0 → long, factor < 0 → short, `max_holding_period=1200`, zero fees during mining; score = annualized return / max drawdown on the training set.
- **Search setup** (`toolkit/setupGPlearn.py`): population sized by `calculate_structural_population()` — a structural capacity bound that covers the depth-1 search space (all `op(feature)` / `op(feature, feature)` building blocks) with a safety factor; 15 generations; the 5 least-correlated programs are kept from a hall of fame of 50 (`n_components=5`).
- **Function set**: `add sub mul div sqrt log abs neg inv max min` plus custom numba-JIT rolling operators from `Rolling_Func.py`: `delta`, `ts_rank`, `ts_mean`, `ts_std`, `ts_min`, `ts_max` (window = 48 bars = 24 h).
- **Evaluation**: 70/30 train/test split; each mined factor is re-backtested out-of-sample, stats printed, the expression tree exported as `CTA_alpha_factor_<i>.png`, and the GP run history (fitness & program length per generation) plotted via `Plotting.py`. A run log is written to `CTA_Factor_2_<MMDD>.log`.

> Note: to hand the engineered dataset to `CTA_Multi_Factor.py`, uncomment the `to_hdf` line at the end of `basic_features()` — it exports `<SYMBOL>_Kline_FE.h5`.

### 2. `CTA_Multi_Factor.py` — combining the mined alphas

Takes the five factors found by the GP run, defined explicitly in `GA_factors()` (window `w` = 48 bars):

| Alpha | Formula (pandas pseudo-code) | Idea |
|---|---|---|
| `alpha_1` | `Δ(−oi_above_d1 · CVD / global_ls_ratio) + 0.403 + val_gap` | OI-regime-gated order-flow impulse vs. retail positioning, plus valuation gap |
| `alpha_2` | `R − max_w(R − max_w(ER))`, `R = rank_w(1 / toptrader_lsr_account)` | contrarian top-trader positioning rank, corrected by trend-efficiency peaks |
| `alpha_3` | `Δ(min_w(Volume) / global_ls_ratio)` | change in baseline volume scaled by retail long/short ratio |
| `alpha_4` | `(taker_buy_volume · oi_above_d1) / (Volume · (−0.520)) · Δ(global_ls_ratio)` | taker-buy share in OI-supported regimes × retail positioning change (contrarian) |
| `alpha_5` | `rank_w(ER) + val_gap` | trend-efficiency percentile plus valuation gap |

- `multi_factor_signal(data, k)` enumerates **all C(5, k) combinations** of the alphas, builds a sign-vote composite `Σ sign(alpha_i)`, backtests each combo with the vectorized backtester (composite > 0 → long, < 0 → short) and ranks all combos by Sharpe (also Annualized Mean, MaxDD, PnL, WinRate). The current `__main__` evaluates the full 5-factor vote on the 30% test split.
- Also included: Random-Forest sanity checks (`evaluate` — R² / explained variance; `bin_eval` — up/down classification report) for comparing original vs. GP features, and factor distribution plots (`plot_alpha_dist`, plotly/seaborn).

### 3. `Multi_Factor_BT.py` — standalone walk-forward backtest

A self-contained event-driven backtester (`Backtesting_CTA_MF`), independent of `toolkit/backtest.py`, used to validate the mined factors under realistic execution.

- Rebuilds the full 30-min feature stack and the same five alphas from raw 1-min klines + 5-min metrics per symbol (alphas 2–4 z-scored), then trades a chosen signal `sig` — currently `alpha_3`; weighted multi-alpha combos are provided commented-out.
- **Execution**: signals shifted one bar, filled at the next bar's open. Long entry `sig ≥ 0.2`, long exit `sig ≤ −1.7`; short entry `sig ≤ −0.2` additionally gated by OI conditions (`val_gap ≤ 1.5` and OI above its lower Bollinger band), short exit `sig ≥ 1.7`.
- **Risk management**: ATR-percent stops — percent true range smoothed with EMA(5) (`atr_pct`); stop-loss at `5 × atr_pct` adverse move, take-profit at 1× the stop distance; a fixed ±5% SL / 2.5:1 TP mode is available via `use_atr=False`. Taker fee 0.04% per side (0.08% round trip).
- **Portfolio & reporting**: long and short books combined 50/50; returns resampled daily → Sharpe (√252), cumulative PnL plot, and a per-symbol QuantStats HTML report written to the configured output directory.
- **Walk-forward loop** (`backtesting_rolling()`): calibration window ≈ 1058 days before `bt_start` (default 2025-11-25), parallelized across the symbol universe with `ProcessPoolExecutor` (currently restricted to `ETHUSDT` and a single window). Requires the listing-date pickle `BN_Perp_Start_Date_2022_202510.pickle` (a symbol needs ≥ 60 days of history before the calibration end). Errors are logged to `BN_TLSR_BT_v2_<side>_ErrorLog_<MMDD>.log`.

### Supporting modules

- `Data.py` — `DataLoader`: loads & merges klines + futures metrics into 30-min bars (see *Data requirements*).
- `Rolling_Func.py` — numba-JIT rolling primitives (`ts_mean/std/rank/min/max/sum/prod/argmax/argmin`, `delta`, `delay`, `scale`) wrapped as custom gplearn functions; default window 48 bars.
- `factors.py` — hand-built indicator library: Parkinson high-low volatility, price density, Kaufman Efficiency Ratio.
- `Plotting.py` — GP run diagnostics: best/average fitness and program-length (bloat control) per generation.
- `toolkit/setupGPlearn.py` — new helpers: `my_gplearn_transf()` (SymbolicTransformer with custom backtest-driven fitness), `gplearn_ex()` (lightweight Spearman-metric variant), `calculate_structural_population()` (population sizing via the structural capacity bound).

### How to run

```bash
# 0. Edit the HDF5 data paths in Data.py / Multi_Factor_BT.py first

# 1. Mine factors on 30-min ETHUSDT bars
python CTA_Factor_2.py

# 2. Combine the mined alphas and rank all combinations
#    (requires <SYMBOL>_Kline_FE.h5, see note in section 1)
python CTA_Multi_Factor.py

# 3. Walk-forward validation with fees and ATR stops
python Multi_Factor_BT.py
```

### Additional dependencies

`TA-Lib`, `numba`, `scikit-learn`, `plotly`, `seaborn`, `quantstats`, `optuna`, `graphviz` (plus the system Graphviz binary), `dill`, `pdf2image`, `tables` (PyTables, for HDF5).

---

## Original demo: stock timing & selection factors（原项目说明）

本项目使用gplearn模型进行因子生成，具体由以下两个文档构成  
- `timing_factor.py` 通过收益与回撤的比值生成时序因子  
- `stock_selection_factor.py` 通过5日IC生成选股因子    

本文档将说明各文件作用，如何使用本项目以及成果展示。如果希望进一步了解遗传算法的理论内容，可以参考`遗传算法实证思路梳理.pdf`
<!-- 在适应度函数定义方面，本文档采用收益回撤比进行定义。如何根据遗传规划算法得到因子值投资的细节参见simple-backtest项目。   -->

关于如何回测，新增了`factor_test.py`，可以快速进行多因子回测。对于主流回测框架的梳理，我目前发布在[https://wjsbjl.github.io/simple-backtest/](https://wjsbjl.github.io/simple-backtest/)，欢迎交流讨论
### 主要文档说明
* `gplearn`
  * `functions.py` 加了自己的函数
  * 其他py文件改了一些细节，使得可以输入ndarray
* `toolkit`
  * `backtest.py` 向量化回测框架
  * `DataProcess.py` 数据处理
  * `setupGPlearn.py` 设定gplearn
  * `IC.py` 计算IC
  * `my_plot.py` 画图的类
  * `factor_test.py` 向量化执行多因子回测,可以结合demo放到`stock_selection_factor.py`里    
* `遗传算法实证思路梳理.pdf` 梳理遗传算法实证思路和本项目基本设定
* `timing_factor.py` 生成时序因子。这里通过收益/回撤的比值来刻画因子好坏，没考虑手续费，生成的因子结果还不错  
* `stock_selection_factor.py` 生成截面因子。这里通过`fadj_close`计算收益，可以换成`vwap`

### 使用方法
下载本文档 (Unix)
```
cd /path/to/your/directory
git clone git@github.com:wjsbjl/use-gplearn-to-generate-CTA-factor.git
cd ./use-gplearn-to-generate-CTA-factor
```
生成时序因子
```
python timing_factor.py
```
生成截面因子
```
python stock_selection_factor.py
```

### 模型效果展示
生成的截面因子形式如下（这里可能因为输入的数据已经是处理后的因子）

<img src="result/factor/factor2.jpg" width="200">

IC如下(5日IC -5.76%，10日IC -7.69%)
![IC](result/plot/1因子IC图.jpg)

生成的时序因子形式如下

<img src="result/factor/factor1.jpg" width="350">

测试集内,回测效果如下
![回测效果](./result/backtest/%20[0.0,%200.0].png)

<!-- ## 版本说明
231127 `gplearn 1.0`
- 修改gplearn包，完成时序和选股因子生成

230831 `gplearn 2.0`
- 删去原有回测框架，改用更稳定的向量化回测
- 修改主文件形式和因子生成方法
- 曾经通过如下方法输入数据，在3.2被优化掉了
```Python
score_func_final = partial(score_func_basic, train_data=train_data)
score_func_final.__code__ = score_func_supplement.__code__
```

230303 `gplearn 1.0 `
- 基于简易的回测生成因子
- 预计单次回测及生成统计量运行时间为1.6s  
- 预计单次回测及生成统计量和图表运行时间为4.4s  

230215 通过input函数实现半自动化调参和结果保存，方便使用。
- 非常naive
- 预计单次回测及生成统计量运行时间为1.6s  
- 预计单次回测及生成统计量和图表运行时间为4.4s -->
