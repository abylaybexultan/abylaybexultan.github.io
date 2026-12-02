"""Simulated Almaty hikes: explore and predict duration."""
# Install: pip install numpy pandas scikit-learn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
rng=np.random.default_rng(2310); n=400
trails=np.array(["Kok-Zhailau","Big Almaty Lake","Furmanov Peak","Medeu-Shymbulak"])
trail=rng.choice(trails,n); distance=np.clip(rng.normal(8.5,2,n),3,15)
elevation=np.clip(220+65*distance+rng.normal(0,120,n),80,1500)
group=rng.integers(1,7,n); season=rng.choice(["winter","spring","summer","autumn"],n)
minutes=np.exp(4.2+.09*distance+.0007*elevation+.025*group+rng.normal(0,.16,n))
df=pd.DataFrame({"distance_km":distance,"elevation_m":elevation,"group_size":group,"trail":trail,"season":season,"minutes":minutes})
X=df.drop(columns="minutes"); y=np.log(df.minutes)
prep=ColumnTransformer([("num",StandardScaler(),["distance_km","elevation_m","group_size"]),("cat",OneHotEncoder(handle_unknown="ignore"),["trail","season"])])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=2310)
model=make_pipeline(prep,LinearRegression()).fit(Xtr,ytr); pred=np.exp(model.predict(Xte)); actual=np.exp(yte)
print(f"n={n}; holdout MAE={mean_absolute_error(actual,pred):.1f} min; RMSE={mean_squared_error(actual,pred)**.5:.1f} min; R2(log)={r2_score(yte,model.predict(Xte)):.3f}")
