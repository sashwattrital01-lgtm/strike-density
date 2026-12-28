# Strike Density — Methods, Provenance, and Limitations

## 1. Research Question

What risk-neutral terminal price distribution $q(S_T)$ is consistent with observed end-of-day SPY option quotes?

All estimates are **risk-neutral** distributions implied by market option prices conditional on the observed strike support. They are **not** real-world probabilities, forecasts, or trading advice.

## 2. Data Source, Licensing, and Selection

- **Dataset**: Kyle Graupe, *SPY Daily EOD Options Quotes (2020–2022)*, Kaggle version 1
- **Public URL**: https://www.kaggle.com/datasets/kylegraupe/spy-daily-eod-options-quotes-2020-2022
- **Download endpoint** (`engine/source.py`): `https://api.kaggle.com/v1/datasets/download/kylegraupe/spy-daily-eod-options-quotes-2020-2022?datasetVersionNumber=1`
- **License / data rights**: CC0 (public domain dedication on Kaggle)
- **Archive member**: `spy_2020_2022.csv` inside `spy-v1.zip` (raw archive is ignored by Git and never committed)
- **Pinned SHA-256**: `33a7dc2dfe9dd7bd0f52f155e39511b4cf4ed2c1f91e23e9e8f54c1d486a1e5a`
- **Pinned scan counts**: `3,589,079` CSV rows across `758` distinct trading dates (`2020-01-31` to `2022-12-30` month-end coverage)
- **Panel selection rule**:
  - **Dates**: Last trading session of each calendar month (`36` month-end dates).
  - **Horizons**: Nearest listed expiry (distinct within each date) to target DTE in `{7, 14, 30, 60, 90}` days (`180` calibrated surfaces; realized DTE ranges `6–92` days).
  - **Quote filtering**: Require finite positive strike `< 5 * spot`, positive bid, and strictly positive spread (`ask > bid`). Retain strikes inside `[0.35 * F, 1.90 * F]`. Use calls for `K >= F` and out-of-the-money puts converted to synthetic calls via put-call parity for `K < F`. Across the `180` surfaces, `28,680` raw rows yield `25,110` valid OTM call-equivalent quotes (`9,728` calls, `15,382` put-parity calls; `3,570` excluded).

## 3. Exact Mathematical Formulation

### 3.1 Put-Call Parity Forward and Discount Factor

For near-ATM pairs with valid call and put quotes inside $|K / S - 1| \le 0.10$ (falling back to $0.25$ if fewer than 5 pairs), fit ordinary least squares to:

$$
C_{\text{mid}}(K) - P_{\text{mid}}(K) = \alpha + \beta K + \varepsilon
$$

The raw parity discount factor is $\text{DF}_{\text{raw}} = -\beta$. To reflect nonnegative USD rates over 2020–2022, clamp to:

$$
\text{DF} = \min\big(\max(\text{DF}_{\text{raw}}, 0.95), 1.0\big)
$$

and re-estimate the parity forward at the capped discount factor:

$$
F = \frac{1}{n} \sum_{i=1}^{n} \left(K_i + \frac{C_{\text{mid}}(K_i) - P_{\text{mid}}(K_i)}{\text{DF}}\right)
$$

Out-of-the-money puts ($K < F$) are converted to call-equivalent quotes with:

$$
C_{\text{bid}}(K) = P_{\text{bid}}(K) + \text{DF}(F - K), \qquad
C_{\text{ask}}(K) = P_{\text{ask}}(K) + \text{DF}(F - K)
$$

Units: `F`, `K`, and option prices are in **USD per share** (`$/share`); `DF` is dimensionless; `T = DTE / 365` is in years; the displayed implied continuously compounded rate is $r = -\ln(\text{DF}) / T$.

### 3.2 Constrained Convex Monotone Call Curve (NNLS)

On a uniform strike grid $k_0 < k_1 < \dots < k_m$ spanning the observed support $[K_{\min}, K_{\max}]$ with $m + 1 = 81$ points and spacing $h = (k_m - k_0)/m$, parameterize the piecewise-linear call curve using nonnegative parameters $\theta = (C_0, b, u_1, \dots, u_{m-1}) \ge 0$:

$$
C_j = C_0 - h j b - h \sum_{\ell=1}^{m-1} \min(j, \ell)\, u_\ell
$$

Segment slopes satisfy $s_j = (C_{j+1} - C_j)/h = -b - \sum_{\ell > j} u_\ell$, so monotonicity ($s_j \le 0$) and convexity ($s_j - s_{j-1} = u_j \ge 0$) hold by construction. Observed quotes at strike $K_i$ are interpolated linearly onto adjacent grid knots.

Nonnegative least squares (`scipy.optimize.nnls`) minimizes:

$$
\min_{\theta \ge 0} \;
\sum_{i=1}^{N} \big(\hat{C}(K_i) - C_i^{\text{obs}}\big)^2
+ w_F^2 \big(C_0 + k_0 (b + \textstyle\sum_\ell u_\ell) - \text{DF}\cdot F\big)^2
+ \lambda^2 \sum_{\ell=1}^{m-1} u_\ell^2
$$

with defaults $w_F = 1.0$ (`FORWARD_WEIGHT`) and $\lambda = 1.0$ (`SMOOTHING_LAMBDA`). The fitted curve is floored against discounted intrinsic value $\text{DF} \cdot \max(F - k_j, 0)$ and zero.

### 3.3 Breeden-Litzenberger Density, Tails, CDF, and Implied Forward

With segment slopes $s_j = (C_{j+1} - C_j)/h$ and discrete curvature $\Delta s_j = \max(s_{j+1} - s_j, 0)$:

- Interior probability masses at knots $k_1, \dots, k_{m-1}$: $p_j = \Delta s_{j-1} / \text{DF}$
- Risk-neutral density (unit: `1/USD`, density per `$1` of strike): $q(k_j) = p_j / h$
- Tail masses outside the observed strike support:
  $$
  p_L = \max\big(0, 1 + s_0 / \text{DF}\big), \qquad
  p_R = \max\big(0, -s_{m-1} / \text{DF}\big)
  $$
- Masses are normalized by $p_L + \sum_j p_j + p_R$ (on all 180 real surfaces the pre-normalization total equals `1.0` within `4.44e-16` and no slope falls below `-DF`).
- Cumulative distribution on the 81-point grid: $\text{CDF}(k_0) = p_L$, $\text{CDF}(k_j) = p_L + \sum_{r=1}^{j} p_r$, $\text{CDF}(k_m) = 1 - p_R$.
- Linearly extrapolated forward consistency:
  $$
  C(0) = C_0 - s_0 k_0, \qquad F_{\text{implied}} = C(0) / \text{DF}, \qquad \text{gap} = F_{\text{implied}} - F
  $$
  This equals the exact expectation when left-tail mass sits at $K = 0$ and right-tail mass sits at $K_R = k_m + C_m / (-s_{m-1})$.

### 3.4 Lognormal Baseline (Black-76)

Fit a single implied volatility $\sigma \in [0.01, 3.0]$ by bounded scalar minimization of squared call-equivalent mid errors:

$$
C_{\text{B76}}(K) = \text{DF}\big(F \Phi(d_1) - K \Phi(d_2)\big), \quad
d_1 = \frac{\ln(F/K) + \frac{1}{2}\sigma^2 T}{\sigma \sqrt{T}}, \quad
d_2 = d_1 - \sigma \sqrt{T}
$$

The matching risk-neutral density, CDF, and quantile satisfy $E[S_T] = F$:

$$
q_{\text{LN}}(K) = \frac{\phi(d_2)}{K \sigma \sqrt{T}}, \qquad
\text{CDF}_{\text{LN}}(K) = \Phi(-d_2), \qquad
Q_{\text{LN}}(u) = F \exp\big(-\tfrac{1}{2}\sigma^2 T + \sigma \sqrt{T}\,\Phi^{-1}(u)\big)
$$

By Breeden-Litzenberger, $\partial C_{\text{B76}} / \partial K = -\text{DF}(1 - \text{CDF}_{\text{LN}}(K))$ and $\partial^2 C_{\text{B76}} / \partial K^2 = \text{DF}\cdot q_{\text{LN}}(K)$.

## 4. Validation Results (Committed Artifacts)

Deterministic interior holdout split (`sorted quote index % 4 == 2` held out; endpoints kept in calibration) across all `180` surfaces:

| Metric | Constrained convex | Lognormal baseline |
|---|---:|---:|
| Full-sample median RMSE ($/share) | `0.016146` | `0.884951` |
| Full-sample mean RMSE ($/share) | `0.024974` | `1.013580` |
| Holdout median RMSE ($/share) | `0.018685` | `0.892117` |
| Holdout mean RMSE ($/share) | `0.032248` | `1.018871` |
| Surfaces beating lognormal (full / holdout) | `100%` (180/180) | — |
| Median RMSE improvement (full / holdout) | `97.78%` / `97.075%` | — |
| Median bid-ask spread containment (full) | `89.53%` | `1.49%` |

- Total probability mass across all 180 surfaces: min `1.0`, max `1.0` (max left tail `0.6488%`, max right tail `1.8272%`).
- Forward consistency gap $|F_{\text{implied}} - F|$: median `0.000039` $/share, max `0.000596` $/share.
- Raw parity DF exceeded `1.0` on `76.67%` of surfaces and was capped at `1.0`.

## 5. `engine.analyze(params)` Output and `extra` Schema

`engine/__init__.py` exports `catalog()` and `analyze(params)`. Request controls: `date`, `horizon`, `model` (`constrained` | `lognormal`), `view` (`density` | `calls` | `cdf`), and `level` (`80`–`99`, step `1`, unit `%`).

Returns `{metrics, chart, rows, note, extra}` (JSON-safe, finite numbers only):

- `metrics`: 4 items — `Forward`, `Quote repricing RMSE`, `Forward consistency gap`, `<level>% probability interval width`.
- `chart`: `{title, unit, a, b, points}` (`79` points for `density`, `81` for `cdf`, `n_quotes` points with `lo`/`hi` bid-ask bands for `calls`).
- `rows`: flat per-strike quote repricing diagnostics (`Strike`, `Quote`, `Observed mid`, `Bid`, `Ask`, `Constrained call`, `Lognormal call`, `Constrained error`, `Lognormal error`, `Constrained inside spread`, `Lognormal inside spread`).
- `extra`:
  - `date`, `expiry`, `target_days`, `dte`, `spot`, `forward`, `discount_factor`, `raw_parity_df`, `implied_rate_pct`, `sigma_lognormal`, `model`, `view`, `level`, `probability_above_forward_pct`
  - `support`: `{low, high, grid_points, density_points}`
  - `density_grid`: `{strikes: float[79], constrained_density: float[79], lognormal_density: float[79], unit: "1/USD", strike_unit: "USD per share"}`
  - `cdf_grid`: `{strikes: float[81], constrained_cdf: float[81], lognormal_cdf: float[81]}`
  - `intervals`: `{level, model, low, high, width, low_support_limited, high_support_limited, constrained: {...}, lognormal: {...}}`
  - `fit`: `{n_quotes, n_calls, n_put_parity, constrained_rmse, lognormal_rmse, holdout_n, holdout_rmse_constrained, holdout_rmse_lognormal}`
  - `tail_mass`: `{constrained_left_pct, constrained_right_pct, constrained_interior_pct, constrained_total_pct}`
  - `forward_consistency`: `{parity_forward, constrained_implied, constrained_gap, lognormal_implied}`

## 6. Dependencies and Rebuild Instructions

Runtime/dev dependencies pinned in `pyproject.toml` and `uv.lock`: `numpy`, `scipy`, `httpx`, `fastapi`, `uvicorn`, `reportlab`, `pytest`, `ruff` (Python `>=3.11`, `[tool.uv] package = false`).

```powershell
uv sync --python 3.11
uv run --locked python -m engine.build --verify     # verify committed artifacts offline
uv run --locked python -m engine.build --offline    # rebuild if raw archive present, else verify
uv run --locked python -m engine.build --strict     # require raw archive (downloads if missing)
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python ../work/studies-1228/audit.py --core
```

Set `STRIKE_DENSITY_RAW` or pass `--raw <path>` to point at a verified copy of `spy-v1.zip`.

## 7. Limitations

- **Risk-neutral vs physical**: Option-implied densities embed risk premia, skew, and jump pricing; they must not be interpreted as real-world return odds.
- **American exercise & dividends**: SPY options are American-style on a dividend-paying ETF. Put-call parity regression is an approximation; raw parity discount factors exceeded `1.0` on `76.67%` of surfaces and were capped at `1.0` (setting median implied rate to `0%`).
- **Short-dated implied-rate noise**: Annualizing a small discount-factor noise by `365/DTE` produces elevated implied rates on 6–14 day chains (max `28.63%` on `2021-11-30|7` with `dte=6, DF=0.995305`).
- **Finite strike support**: Constrained density is supported on observed filtered strikes `[K_min, K_max]`. Tail probability outside the grid is reported explicitly as `left_tail`/`right_tail` and probability intervals reaching the boundary are flagged as support-limited.
- **Discrete smoothing bias**: Fixed L2 curvature penalty $\lambda = 1.0$ trades variance against peak sharpness uniformly across all maturities; no adaptive cross-validation per expiry is performed.
- **Month-end snapshot**: Only 36 month-end sessions (2020–2022) and 5 target horizons are included in the compact offline artifact.
