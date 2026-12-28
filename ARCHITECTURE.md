# Strike Density architecture

## Research question

What terminal price distribution is consistent with observed option quotes?

Real SPY option chains via Kaggle kylegraupe/spy-daily-eod-options-quotes-2020-2022, cached ../volatility-field/data/raw may be read. Estimate Breeden-Litzenberger density with convex/monotone call curve, discount handling and tail support caveats, compare fitted lognormal, mass and forward consistency, probability intervals by expiry. Include calibrated curve, probabilities and quote repricing diagnostics. Risk-neutral, no real-world odds claims.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
