import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class AnomalyModels:
    def __init__(self):
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(
            n_estimators=400,
            contamination=0.01,
            random_state=42
        )
        self.pca = PCA(n_components=0.95)

    def fit(self, X):
        Xs = self.scaler.fit_transform(X)
        self.iforest.fit(Xs)
        self.pca.fit(Xs)

    def score(self, X):
        Xs = self.scaler.transform(X)
        if_score = -self.iforest.decision_function(Xs)
        pca_score = np.linalg.norm(
            Xs - self.pca.inverse_transform(self.pca.transform(Xs)),
            axis=1
        )
        return if_score, pca_score
