import pandas as pd
from sklearn.preprocessing import TargetEncoder
import pickle

class ModelGenerationTargetEncoder:
    def __init__(self, random_state=42):
        self.encoder = TargetEncoder(
            target_type="continuous",
            random_state=random_state
        )
        self.column_name = "model_generation"
        self.is_fitted = False

    def fit_transform(self, X, y):
        X = X.copy()

        encoded = self.encoder.fit_transform(X[[self.column_name]], y)

        X[self.column_name + "_te"] = encoded.ravel()
        X = X.drop(columns=[self.column_name])

        self.is_fitted = True
        return X

    def transform(self, X):
        if not self.is_fitted:
            raise ValueError("Encoder is not fitted")

        X = X.copy()

        encoded = self.encoder.transform(X[[self.column_name]])

        X[self.column_name + "_te"] = encoded.ravel()
        X = X.drop(columns=[self.column_name])

        return X
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)