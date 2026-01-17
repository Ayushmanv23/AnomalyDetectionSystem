import pandas as pd
import numpy as np

from core.feature_store import build_features
from core.models import AnomalyModels
from core.ensemble import consensus_score
from core.attribution import root_cause

df = pd.read_csv("data/sensor_logs.csv")
sensor_cols = df.select_dtypes(include=np.number).columns

features = build_features(df, sensor_cols)

model = AnomalyModels()
model.fit(features.iloc[:500])   # assume early data is healthy

if_score, pca_score = model.score(features)
final_score = consensus_score(if_score, pca_score)

threshold = np.percentile(final_score, 99)
status = ["Anomaly" if s > threshold else "Normal" for s in final_score]

root = root_cause(features)

features["anomaly_score"] = final_score
features["status"] = status
features["root_cause"] = root

features.to_csv("data/anomaly_results.csv")

print("Inference completed. Results saved.")
