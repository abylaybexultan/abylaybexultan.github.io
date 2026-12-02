# Forest Fires: can weather predict burned area?

**Team project:** Abylay Bexultan and Azamatuly Khamza. The proposal developed the research question; this repository includes a reproducible baseline analysis using the UCI data.

## Question and method

Can recorded weather measurements (temperature, relative humidity, wind, and rain) predict the burned area of a forest fire? This is a regression and prediction question. Burned area is strongly right-skewed, so the analysis predicts `log(1 + area)` and compares a mean-only baseline, ordinary linear regression, and a random forest on the same held-out 20% test split (random seed 42).

## Results and limits

Run `python analysis.py` to print the exact held-out MAE, RMSE, and R² in log-area units. Since most records have zero or very small burned area and extreme events are rare, scores can be modest; results should not be used as operational fire forecasts. The dataset has 517 observations from Montesinho Natural Park, Portugal, collected from fire/weather records in 2000–2003. Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/162/forest+fires).

## Files

- `analysis.py`: reproducible train/test comparison and plot generation.
- `forestfires.csv`: original dataset.
- `forestfires.names`: original variable descriptions.
- `burned-area-distribution.png`: target distribution, with log transform.

Install `requirements.txt` with Python 3.10+ before running.
