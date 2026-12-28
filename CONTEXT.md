# Strike Density
 
 ## Research question

What terminal price distribution is consistent with observed option quotes?

Real SPY option chains via Kaggle kylegraupe/spy-daily-eod-options-quotes-2020-2022, cached ../volatility-field/data/raw may be read. Estimate Breeden-Litzenberger density with convex/monotone call curve, discount handling and tail support caveats, compare fitted lognormal, mass and forward consistency, probability intervals by expiry. Include calibrated curve, probabilities and quote repricing diagnostics. Risk-neutral, no real-world odds claims.
 
 [Project brief](https://www.instagram.com/p/DcjNI5sjfrL/) · Option-implied distribution · DeepSeek
 
 ## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.


 ## Integration checks
 
 Use branch `feat/analytics`. Keep the trained demo compact, CPU only, offline, and quick. Set `[tool.uv] package = false`. If PyTorch is necessary use a CPU wheel index with uv. Test `uv run --locked python verify_analysis.py --core`. Default and neighboring settings must have evidence and chart points. Expose density grid with strikes in `extra` and document the exact schema. Document source citations, dependencies and data rights. Only use permitted evidence for distribution. Supply original code and validation. Do not edit outside this repository, build UI, edit service.py, or publish.
 
 ## Module log
 
### Analytical base handoff (`feat/analytics`)

- **Modules**:
  - `engine/__init__.py` — exports `catalog()` and `analyze(params)` serving compact committed artifacts offline (no network, no request-time fitting, no `custom_routes` needed).
  - `engine/core.py` — Black-76 pricing, lognormal PDF/CDF/quantile, put-call parity forward & discount-factor estimation (capped to `[0.95, 1.0]`), OTM call-equivalent quote filtering, NNLS convex/monotone decreasing piecewise-linear call curve and discrete Breeden-Litzenberger density/tail mass/CDF, lognormal baseline calibration, and deterministic interior holdout evaluation (`sorted quote index % 4 == 2`).
  - `engine/source.py` — pinned Kaggle v1 archive (`kylegraupe/spy-daily-eod-options-quotes-2020-2022`, CC0, `spy_2020_2022.csv`, SHA-256 `33a7dc2dfe9dd7bd0f52f155e39511b4cf4ed2c1f91e23e9e8f54c1d486a1e5a`) streaming scanner and resilient downloader (timeouts, bounded retries, oversize check, SHA-256 validation, atomic replacement).
  - `engine/build.py` — repeatable CLI `python -m engine.build` (`--verify`, `--offline`, `--strict`, `--raw`).
  - `docs/methods.md` — exact math, data URL, CC0 license, `extra` schema, rebuild commands, and limitations.
- **Committed compact artifacts** (`data/`, ~1.61 MB total, no raw files): `surfaces.npz`, `metadata.json`, `evaluation.json`, `eda.json` covering `36` month-end dates (`2020-01-31` to `2022-12-30`) × `5` target horizons (`7, 14, 30, 60, 90` days; realized DTE `6–92`) = `180` calibrated surfaces, `25,110` valid OTM call-equivalent quotes (`9,728` calls, `15,382` put-parity calls; `3,570` excluded from `28,680` selected expiry rows; `3,589,079` raw CSV rows across `758` trading dates scanned).
- **Controls** (`catalog()["controls"]`): `date` (36 month-end selects, default `2022-06-30`), `horizon` (`7|14|30|60|90`, default `30`), `model` (`constrained|lognormal`, default `constrained`), `view` (`density|calls|cdf`, default `density`), `level` (range `80–99`, step `1`, unit `%`, default `95`).
- **`extra` schema**: `date`, `expiry`, `target_days`, `dte`, `spot`, `forward`, `discount_factor`, `raw_parity_df`, `implied_rate_pct`, `sigma_lognormal`, `model`, `view`, `level`, `probability_above_forward_pct`, `support`, `density_grid` (`strikes[79]`, `constrained_density[79]`, `lognormal_density[79]`, `unit: "1/USD"`, `strike_unit: "USD per share"`), `cdf_grid` (`strikes[81]`, `constrained_cdf[81]`, `lognormal_cdf[81]`), `intervals`, `fit`, `tail_mass` (always constrained model tail mass; `metrics` and `intervals` switch with `model`), `forward_consistency` (always constrained implied vs parity forward; `metrics[2]` switches with `model`).
- **Actual metrics** (`data/evaluation.json` / `data/eda.json`):
  - Full-sample median RMSE (`$/share`): constrained `0.016146` vs lognormal `0.884951` (`97.78%` median improvement; constrained better on `180/180` surfaces).
  - Holdout median RMSE (`$/share`): constrained `0.018685` vs lognormal `0.892117` (`97.075%` median improvement; constrained better on `180/180` surfaces).
  - Median bid-ask spread containment: constrained `89.53%` vs lognormal `1.49%`.
  - Total mass `1.0` on all 180 surfaces (pre-normalization max error `4.44e-16`, zero slope violations below `-DF`, max left tail `0.6488%`, max right tail `1.8272%`).
  - Forward consistency gap `|F_implied - F|`: median `0.000039` $/share, max `0.000596` $/share.
- **Refresh commands**: `uv sync --python 3.11`, `uv run --locked python -m engine.build --verify`, `uv run --locked python -m engine.build --offline`, `uv run --locked python -m engine.build --strict`.
- **Verification**: `57` pytest tests passing (including `tests/test_source.py`), `ruff check .` clean, `ruff format --check .` clean, `python -m engine.build --verify` passing, `python verify_analysis.py --core` passing (`0.07s`).
- **Limitations**: Risk-neutral only (not real-world odds or trading advice); American exercise & dividend effects cause raw parity DF > 1.0 on `76.67%` of surfaces (capped at `1.0`, median implied rate `0%`); short-dated DF noise inflates annualized implied rate (max `28.63%` on `2021-11-30|7`, `dte=6`); finite strike support with explicit tail mass & support-limited interval flags; fixed smoothing `lambda=1.0`; month-end subset only.
- **Commit**: Recorded in `.ai/STATE.md` after committing on `feat/analytics`.

## Service integration

Verified dfe5594 with the FastAPI service on 28 December 2026. The 70 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. The project-specific controls and results are in `Experience.tsx`. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 70 Python tests and 6 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
