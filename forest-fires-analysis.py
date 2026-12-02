"""Baseline prediction analysis for UCI Forest Fires (dataset 162)."""
# Install: pip install ucimlrepo pandas scikit-learn
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

data=fetch_ucirepo(id=162)
X=data.data.features[["temp","RH","wind","rain"]]
y=np.log1p(data.data.targets["area"])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=42)
models={"Mean baseline":DummyRegressor(),"Linear regression":LinearRegression(),"Random forest":RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1)}
for name,model in models.items():
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    print(f"{name:20s} MAE={mean_absolute_error(yte,pred):.3f} RMSE={mean_squared_error(yte,pred)**.5:.3f} R2={r2_score(yte,pred):.3f}")
