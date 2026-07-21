# Reproduction report — use-gplearn-to-generate-CTA-factor, run 2026-07-21

Attempt to run every workstream in this repository end to end and check the
output against the results it ships with, and against the three research PDFs on
Drive.

**Result, by workstream:**

| Workstream | Reference | Reproduces? |
|---|---|---|
| Selection factor (`stock_selection_factor.py`) | README IC figures | **Yes, exactly** |
| Timing factor (`main.py` / `timing_factor.py`) | committed backtest plot | **Yes, after fixing a defect** |
| Factor combination (`CTA_Multi_Factor.py`) | *Multi-Factor Model Combination.pdf* | **Yes, to within one bar of data** |
| Walk-forward validation (`Multi_Factor_BT.py`) | *Factor_Model_Performance_Dynamics.pdf* | **No** — run parameters were never recorded |
| GP factor mining (`CTA_Factor_2.py`) | *Alpha_Factor_Mining (Single Factor).pdf* | **Not attempted** — search config has drifted, and the seed is not binding |

---

## 1. Environment

Python 3.11.15, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.9.0, numba 0.66.0,
TA-Lib 0.7.1, quantstats 0.0.81. The repository vendors its own gplearn, so no
gplearn package is installed.

System packages needed beyond pip: `graphviz` and `poppler` — `gp_save_factor`
renders the expression tree through `dot` and converts it with `pdf2image`,
which shells out to `pdftoppm`. Without them every entrypoint crashes at the
final save step. `IPython` and `wordcloud` are undeclared imports of
`toolkit/my_plot.py`.

---

## 2. Selection factor — reproduces exactly

`stock_selection_factor.py`, on the shipped `stock_data.pickle` /
`factor_data.pickle`. Cross-sectional mining over a 3-D panel, fitness = mean
absolute Spearman IC.

| | This run | README |
|---|---|---|
| 5-day IC mean | **-0.0576** | **-5.76%** |
| 10-day IC mean | **-0.0769** | **-7.69%** |
| Mined factor | `abs(amount_21)` | — |

IC std 0.1487 / 0.1443, IR -0.3871 / -0.5328.

The regenerated `result/factor/factor2.gv` is **byte-identical** to the
committed one, so the mined expression is the same tree, not merely a similar
one.

---

## 3. Timing factor — reproduces, but only after fixing a defect

`main.py` (and `timing_factor.py`, which is byte-identical to it) could not run
to completion, and once patched to run, mined a factor unrelated to the backtest
plot committed at `result/backtest/`.

### The defect

Two coupled failures, both from the fitness metric having been switched:

1. `toolkit/setupGPlearn.py`, `my_gplearn()` builds the custom
   backtest metric — annualised return / max drawdown — and then passes
   `metric='pearson'` instead, with `metric=metric` commented out.
2. `main.py:63` was a bare `bt.fees_factor` expression. `bt.fees_factor` is only
   assigned inside `BackTester.run_`, which is reached only via
   `score_func_basic` — the custom metric. Under `'pearson'` that function is
   never called, so the attribute never exists and the script raises
   `AttributeError` before saving any result.

The stray line is itself evidence: it could only ever have worked while the
custom metric was live.

### Effect

| | `metric='pearson'` (as committed) | custom metric (fixed) | Committed plot |
|---|---|---|---|
| Max drawdown | 0.160 | **0.0578** | ~6% |
| Annualised mean | 0.270 | **1.673** → cumulative e^1.673 ≈ 5.3 | ~5.0 |
| Sharpe | 1.306 | 7.591 | — |
| Position panel | gap-filled | **continuously held** | continuously held |
| Mined factor | `div(div(add(div(neg(Open), ...` (32 nodes) | `sub(sub(Close, min(Low, Low)), sub(High, Open))` | — |

With the custom metric restored the regenerated plot is visually
indistinguishable from the committed one: same benchmark curve, same drawdown
troughs at the same dates and depth, same solid position panel.

`my_gplearn_transf()`, used by the crypto workstream, already passed the custom
metric and was left untouched.

---

## 4. Factor combination — reproduces to within one bar

`CTA_Multi_Factor.py` against *Multi-Factor Model Combination.pdf*.

This stage needs no GP mining: the five alphas are hard-coded in `GA_factors()`.
It does need `ETHUSDT_Kline_FE.h5`, which nothing in the repository produces —
the `to_hdf` line in `CTA_Factor_2.basic_features` is commented out.
`experiments/reproduce_combination_tables.py` builds it and runs the ranking for
k = 2..5.

Evaluated on the 70/30 test split: 15,327 rows, `2025-01-15 13:30` ->
`2025-11-30 23:00`.

### Agreement

- **Rank order identical** in all four tables (26 rows).
- **MaxDrawDown identical on 16 of 16 rows.**
- Three rows bit-exact on every metric: `alpha_(2,3)`, `alpha_(1,2)`,
  `alpha_(2,5)`.
- `Annualized_Mean` deviates by exactly one quantised value across the entire
  set — **0.000000, +0.006674, or -0.006675, and nothing else.**

The 5-factor row, the single most precise target:

| | This run | Published |
|---|---|---|
| MaxDrawDown | **0.218142** | **0.218142** |
| WinRate | **0.511176** | **0.511176** |
| Annualized_Mean | 1.798276 | 1.791601 |
| Sharpe | 3.059984 | 3.046874 |

### What the quantisation means

A discrete offset, appearing in only three distinct values with max drawdown
untouched, is not distributional noise. At 30-minute bars over a 15,327-row test
split the annualisation factor is 17,520, so an annualised-mean shift of
0.006674 corresponds to a single bar's return differing by roughly **0.58%**.

The reproduction is therefore accurate to one bar of input data. The sign flip
on `alpha_(2,4)` means the position held on that bar was opposite for that one
combination.

### Why this stage is clean

Its test split starts **2025-01-15**, entirely after the window Binance rewrote
(`2024-03-04 .. 2024-08-22`; see the CTA_BT repo's reproduction report). The
inputs to this stage are almost untouched by that rewrite — unlike the next
stage, whose window spans it completely.

---

## 5. Walk-forward validation — does not reproduce

`Multi_Factor_BT.py` against *Factor_Model_Performance_Dynamics.pdf* and the
quantstats reports in Drive's `PDF_Output/` and `HTML_Output/`.

The published 2-factor model is F2 + F4, matching the commented-out line 317
(`0.5 * alpha_4 + 0.5 * alpha_2`); the 3- and 4-factor models match lines 318
and 319. Those configurations are recoverable. The rest is not.

| | This run | With Z-score enabled | Published |
|---|---|---|---|
| Period | 2 Jan 2023 – 25 Nov 2025 | same | same |
| Cumulative return | 152.49% | 128.2% | 119.74% |
| CAGR | 24.66% | 21.69% | 20.6% |
| Sharpe | 1.09 | 0.96 | **1.83** |
| Max drawdown | -16.27% | -29.29% | **-8.96%** |
| **Time in market** | **72.0%** | **81.0%** | **37.0%** |
| Win days | 48.94% | 48.65% | 55.35% |

A near two-fold gap in time in market is a structural difference, not a data
perturbation. The entry/exit thresholds in the committed code — long entry
`sig >= 0.2`, long exit `sig <= -1.7` — were evidently tuned for the currently
active single signal `alpha_3`, not for a two-factor combination. Enabling the
commented-out Z-score normalisation (which the PDF's `Z(signal)` notation
implies) moves the result further away, not closer.

The PDF states no threshold values, no Z-score lookback, no ATR period and no
TP/SL multiples. **The failure here is unrecorded configuration, not data** —
the same factors reproduce cleanly one stage earlier.

---

## 6. GP factor mining — not attempted, and the seed does not bind

Two independent reasons a rerun would not reproduce
*Alpha_Factor_Mining (Single Factor).pdf*:

**The search configuration has drifted.** The PDF prints the gplearn call used
at the time:

| | PDF | Current code |
|---|---|---|
| `init_depth` | **(2, 6)** | **(1, 3)** |
| population | **5000** | `calculate_structural_population(...)` ≈ **8000** |

Changing tree-depth range and population size changes the random draw sequence
outright; `random_state=42` cannot recover the same five factors. The docstring
comment in `setupGPlearn.py` still reads "树深度最小2层，最大6层" — the value was
changed and the comment was not, which is the drift's own fingerprint.

**The seed is not binding anyway.** `n_jobs=-1` makes gplearn split each
generation across joblib workers by CPU count, so the same seed produces
different results on machines with different core counts.

Cost if run as configured: population ≈ 8,000 × 15 generations ≈ **120,000
backtest evaluations**, single-threaded per evaluation, on ~51k rows — of the
order of 15-20 hours.

Independent evidence the factor definitions are nonetheless intact: the five
expressions printed in the PDF match `GA_factors()` verbatim, and section 4
reproduces the published combination tables from them.

---

## 7. gplearn fork versus upstream

Fork base is **gplearn 0.4.2**, established from a byte-identical `__init__.py`
and confirmed by hunk counts against both 0.4.2 and 0.4.3 (`genetic.py` differs
by 6 hunks from 0.4.2 but 16 from 0.4.3). Upstream's `gplearn/tests/` package was
dropped.

| File | Hunks | Change |
|---|---|---|
| `__init__.py`, `utils.py`, `fitness.py` | 0 | identical to upstream |
| `_program.py` | 2 | `execute()` indexes the last axis (`X[..., t]`) so N-dim arrays work |
| `functions.py` | 3 | +19 custom functions, `_function_map` extended, `pandas` becomes a dependency |
| `genetic.py` | 6 | sklearn input validation disabled; feature count from `X.shape[-1]`; classifier branch commented out |

**The ticket's premise needs correcting: `fitness.py` is byte-identical to
upstream.** No custom metric lives in the fork. Custom metrics are registered
the ordinary upstream way from application code, in `toolkit/setupGPlearn.py`
via `fitness.make_fitness`.

### Fork-only functionality

Code relying on any of these breaks against `pip install gplearn==0.4.2`:

1. **N-dimensional `X`.** Upstream's `_validate_data` / `check_array` reject
   `ndim > 2`. This is what the cross-sectional selection workstream needs.
2. **19 function-set names**: `if`, `gtpn`, `ltpn`, `andpn`, `orpn`, `gtp`,
   `ltp`, `andp`, `orp`, `gtn`, `ltn`, `andn`, `orn`, `delayy`, `delta`,
   `signedpower`, `decayl`, `stdd`, `rankk`.
3. **Skipped validation as a feature** — the fork tolerates non-float dtypes,
   NaN/inf, and mismatched `len(X)` / `len(y)`.

### Regressions the fork carries

Worth knowing before anyone considers upstreaming or upgrading:

- `SymbolicClassifier` is non-functional: `classes_` / `n_classes_` are never
  set, `class_weight` is ignored, the two-class guard is gone.
- `SymbolicTransformer.transform` still calls `check_array`, so it remains
  2-D-only — the N-dim path is end-to-end only for `SymbolicRegressor`.
- Function-name collisions: `gtpn`, `gtp` and `gtn` are all named `'gt'`
  internally (likewise `'and'`, `'or'`, `'lt'`), so exported and printed
  programs cannot distinguish the +1/-1, 1/0 and -1/0 variants.
- `rankk` returns `argsort` positions, not ranks. `signedpower`'s exponent and
  `decayl`'s window are hard-coded (2 and 10).
- `delayy`, `delta`, `decayl`, `stdd`, `rankk` are flat-array operations and
  would fail or mis-broadcast on the 2-D intermediates the N-dim path produces.

---

## 8. Porting cost to crypto symbols

The ticket records this as an open question. **The port already exists**: the
`austin` branch adds `CTA_Factor_2.py` -> `CTA_Multi_Factor.py` ->
`Multi_Factor_BT.py`, documented in the README, operating on 30-minute Binance
USDT-M perpetual bars.

What it cost to make that port runnable off its original machine was plumbing,
not modelling:

- Data paths and the data-vintage suffix were hard-coded to one home directory
  -> `bn_paths.py`, overridable via `BN_HDF_ROOT`, `BN_DATA_SUFFIX`,
  `BN_START_DATE_PICKLE`, defaults unchanged.
- The symbol universe came from `sorted(os.listdir(...))[2:]` -> now lists
  symbols that actually have a kline store.
- The quantstats output directory was hard-coded -> `FACTOR_OUTPUT_DIR`.
- `ETHUSDT_Kline_FE.h5` had no producer -> `experiments/reproduce_combination_tables.py`.

Verified against stores built by the CTA_BT repo: `DataLoader().load_data
('ETHUSDT')` returns 51,093 30-minute bars spanning `2023-01-01 .. 2025-11-30`
with all 14 expected columns.

**The real cost is data, not code.** This pipeline consumes exactly the
`BN_hdf_Kline` / `BN_hdf_Metrics` stores that the CTA_BT repo's downloaders
produce; the two repositories meet there.

---

## 9. What determines whether a stage reproduces

The pattern across all five workstreams is consistent, and it is not about code
quality:

| Stage | How its configuration is carried | Reproduces |
|---|---|---|
| Selection factor | data committed to the repo, parameters in source | yes |
| Timing factor | data committed to the repo, parameters in source | yes, once the metric defect is fixed |
| Factor combination | five alphas hard-coded in source | yes, to one bar |
| Walk-forward validation | thresholds and stops hand-tuned, never written down | no |
| GP mining | search config edited in place, seed undermined by `n_jobs=-1` | not recoverable |

**What was written into the source survived. What stayed in a person's hands did
not.** The two manual handoffs — copying mined expressions into `GA_factors()`,
and comment-toggling which combination is active — are exactly where the audit
trail breaks.

Note that this is deliberate in one direction: those handoffs were left alone
during this work. Automating them would change behaviour and destroy the only
baseline the published results can still be compared against. Freeze the
baseline first, automate second.
