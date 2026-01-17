import pandas as pd
import numpy as np
from core.feature_store import build_features
from core.models import AnomalyModels

df = pd.read_csv("data/sensor_logs.csv")
sensor_cols = df.select_dtypes(include=np.number).columns

features = build_features(df, sensor_cols)

model = AnomalyModels()
model.fit(features)

print("Offline training completed.")
