import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

class StandardScalerTransformer:
    def __init__(self):
        self.standard_scaler = StandardScaler()
        self.is_fitted_ = False

    def fit(self, X):
        X = X.copy()

        self.standard_scaler.fit(X)
        self.is_fitted_ = True

        return self

    def transform(self, X):
        if not self.is_fitted_:
            raise ValueError("Scaler is not fitted")
        
        X = X.copy()
        X_scaled = self.standard_scaler.transform(X)

        return pd.DataFrame(X_scaled, columns = X.columns, index = X.index)
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)



