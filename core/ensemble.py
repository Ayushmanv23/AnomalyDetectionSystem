import numpy as np

def consensus_score(if_score, pca_score):
    if_norm = (if_score - if_score.mean()) / if_score.std()
    pca_norm = (pca_score - pca_score.mean()) / pca_score.std()
    return 0.6 * if_norm + 0.4 * pca_norm
