from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import pickle


class ModelTrainer:
    def __init__(self, model=None, random_state=42):
        self.model = model if model is not None else RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted_ = False

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise ValueError("Model is not fitted")
        return self.model.predict(X)

    def evaluate(self, X, y):
        y_pred = self.predict(X)

        metrics = {
            "MAE": mean_absolute_error(y, y_pred),
            "RMSE": root_mean_squared_error(y, y_pred),
            "R2": r2_score(y, y_pred)
        }
        return metrics
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)