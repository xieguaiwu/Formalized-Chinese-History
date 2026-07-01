# Macroeconomics Structural Ablation

Bayesian SSM + structural ablation applied to macroeconomic theory testing.

## Theories

| Model | Variables | Key Causal Edges |
|-------|-----------|-----------------|
| AR(1) baseline | GDP growth | None (pure autocorrelation) |
| RBC | GDP, productivity | Technology shock → output |
| New Keynesian | GDP, inflation, interest rate | Phillips curve, Taylor rule, price stickiness |
| Minsky | GDP, debt, investment | Debt → fragility → crisis |
| Full | All of the above | All edges combined |

## Data

FRED series:
- GDPC1: Real GDP
- GDPDEF: GDP Deflator
- UNRATE: Unemployment Rate
- FEDFUNDS: Federal Funds Rate
- INDPRO: Industrial Production
- T10Y2Y: 10Y-2Y Treasury Spread
- TOTBUS: Business Sector Debt

## Method

1. Fit all models to each data source
2. Structural ablation: remove one theory's edges, measure WAIC degradation
3. Does removing RBC's technology shock edge hurt prediction?
4. Does removing NK's price stickiness edge hurt prediction?
5. Which theory's edges are most load-bearing in the data?
