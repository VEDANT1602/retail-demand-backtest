# Retail Demand Backtest

Over 30 simulated days, gradient boosting made 4,800 next-day demand forecasts with **22.39% weighted absolute percentage error**. Using sales from the same weekday one week earlier gave **39.99%**. At forecast time both methods knew sales through yesterday, and the booster also knew the promotion schedule. [Forecast code](experiment.py)

| Synthetic test population | Boosted WAPE | Seven-day seasonal WAPE |
| --- | ---: | ---: |
| 4,800 store/SKU/day observations | 0.2239 | 0.3999 |
| 960 observations from SKUs first introduced on day 135 | 0.2278 | 0.4215 |

The [WAPE regression](tests/test_experiment.py#L34) recomputes the forecast error from the committed [prediction rows](results/predictions.csv). The [metrics](results/metrics.json) also show how results change under different underforecast penalties. Those penalties are in arbitrary units. Real replenishment decisions would require on-hand inventory, availability and stockout observations.

The final four SKUs first sold on day 135. By day 150 they each had 15 days of history per store, including the observation used by the seven-day baseline. This slice measures transfer to SKU IDs missing from model fitting. The run below refits the booster from the seeded sales panel. [Data card](docs/data-card.md) · [Forecasts and actuals](results/predictions.csv)

## Backtest locally

Activate a Python 3.11 virtual environment before installing the versions pinned here.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --output runs/local
```

[Project reference](https://github.com/shsarv/Machine-Learning-Projects/tree/028b32244cb688cb1beb0ca90754596aeef5e812/TimeSeries%20Multi%20StoreSales%20prediction) · [Source and artifact hashes](results/manifest.json) · [Project provenance](docs/provenance.md)
