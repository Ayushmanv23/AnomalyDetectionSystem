import numpy as np

def detect_drift(reference_scores, current_scores, threshold=2.5):
    mu, sigma = np.mean(reference_scores), np.std(reference_scores)
    z = abs(np.mean(current_scores) - mu) / sigma
    return z > threshold
