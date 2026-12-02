"""Reproducible baseline analysis of the UCI Forest Fires dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "forestfires.csv")
features = ["temp", "RH", "wind", "rain"]
y = np.log1p(df["area"])
X_train, X_test, y_train, y_test = train_test_split(
    df[features], y, test_size=0.20, random_state=42
)
models = {
    "Mean baseline": DummyRegressor(strategy="mean"),
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                           random_state=42, n_jobs=-1),
}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({"model": name,
                    "MAE (log1p area)": mean_absolute_error(y_test, pred),
                    "RMSE (log1p area)": mean_squared_error(y_test, pred) ** 0.5,
                    "R² (log1p area)": r2_score(y_test, pred)})
result = pd.DataFrame(results)
print("rows, columns:", df.shape)
print("zero burned area:", int((df.area == 0).sum()), "of", len(df))
print(result.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(np.log1p(df["area"]), bins=25, color="#222222", edgecolor="white")
ax.set(title="Burned area is highly concentrated near zero",
       xlabel="log(1 + burned area in hectares)", ylabel="Number of fires")
fig.tight_layout()
fig.savefig(HERE / "burned-area-distribution.png", dpi=170)
