import numpy as np
import pandas as pd

def build_features(df, sensor_cols, window=30):
    features = pd.DataFrame(index=df.index)

    for col in sensor_cols:
        features[f"{col}_mean"] = df[col].rolling(window).mean()
        features[f"{col}_std"] = df[col].rolling(window).std()
        features[f"{col}_trend"] = df[col].rolling(window).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0],
            raw=False
        )
        features[f"{col}_volatility"] = df[col].pct_change().rolling(window).std()

    return features.dropna()
