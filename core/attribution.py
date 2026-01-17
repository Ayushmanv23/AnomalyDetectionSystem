def root_cause(features, baseline_window=100):
    baseline = features.iloc[:baseline_window].mean()
    deviation = (features - baseline).abs()
    return deviation.idxmax(axis=1)
