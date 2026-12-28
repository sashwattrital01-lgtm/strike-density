# Strike Density

**Option-implied distribution · What terminal price distribution is consistent with observed option quotes?**

Option premiums encode a distribution under pricing assumptions. This study checks how well a recovered distribution reproduces the observed quotes and how sensitive conclusions are to the available strikes.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Strike Density dashboard showing what options imply for the default scenario](docs/desktop.png)

## What the default run shows

On 30 June 2022 the fitted forward was $377.01 per share. The constrained fit repriced the option quotes with a root mean squared error of $0.0104 per share. The central 95% interval spanned about $109.91.

| Measure | Result |
| --- | ---: |
| Forward | 377.0075 $/share |
| Quote repricing RMSE | 0.0104 $/share |
| Forward consistency gap | -0 $/share |
| 95% probability interval width | 109.9119 $/share |

`date=2022-06-30` · `horizon=30` · `model=constrained` · `view=density` · `level=95`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/strike-density.git
cd strike-density
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t strike-density .
docker run --rm -p 127.0.0.1:8000:8000 strike-density
```

## Method and scope

The second strike derivative of the call price, divided by the discount factor, estimates a pricing density. Local sliders subtract cumulative probabilities on the fitted strike grid. Limited tail support and American exercise effects constrain interpretation.

**Data** · [Kyle Graupe · SPY end-of-day option quotes 2020–2022 · Kaggle v1 (CC0)](https://www.kaggle.com/datasets/kylegraupe/spy-daily-eod-options-quotes-2020-2022)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

Inspect the probability between two strikes and compare the option-implied curve with the reference distribution.

On 30 June 2022 the fitted forward was $377.01 per share. The constrained fit repriced the option quotes with a root mean squared error of $0.0104 per share. The central 95% interval spanned about $109.91.

The second strike derivative of the call price, divided by the discount factor, estimates a pricing density. Local sliders subtract cumulative probabilities on the fitted strike grid. Limited tail support and American exercise effects constrain interpretation.

## How the pieces connect

```mermaid
flowchart LR
    A["SPY options"] --> B["Validate and prepare"]
    B --> C["What options imply"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **70 Python tests** and **6 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
