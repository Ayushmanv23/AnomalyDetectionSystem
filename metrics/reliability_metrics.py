def mtba(status):
    idx = [i for i, s in enumerate(status) if s == "Anomaly"]
    if len(idx) < 2:
        return None
    return sum(idx[i] - idx[i-1] for i in range(1, len(idx))) / (len(idx)-1)
