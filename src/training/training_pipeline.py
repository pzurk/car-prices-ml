from sklearn.base import BaseEstimator, RegressorMixin, clone

from src.preprocessing.preprocessing import DataPreprocessor
from src.preprocessing.ohe_encoding import OHEEncoder
from src.preprocessing.target_encoding_model_generation import ModelGenerationTargetEncoder
from src.preprocessing.standard_scaling import StandardScalerTransformer 
from src.training.model_trainer import ModelTrainer

class TrainingPipeline(BaseEstimator, RegressorMixin):
    def __init__(self, model=None):
        self.model = model
        self.preprocessor = None
        self.ohe = None
        self.target_encoder = None
        self.scaler = None
        self.trainer = None

    def fit(self, X_train, y_train):
        self.preprocessor = DataPreprocessor()
        self.ohe = OHEEncoder()
        self.target_encoder = ModelGenerationTargetEncoder()
        self.scaler = StandardScalerTransformer()

        model_for_fit = clone(self.model) if self.model is not None else None
        self.trainer = ModelTrainer(model=model_for_fit)

        X_train_scaled, y_train_aligned = self.fit_preprocessors(X_train, y_train)
        self.trainer.fit(X_train_scaled, y_train_aligned)

        return self
    
    def fit_preprocessors(self, X_train, y_train):
        X_train_prep = self.preprocessor.fit_transform(X_train)
        y_train_aligned = y_train.loc[X_train_prep.index]

        X_train_ohe = self.ohe.fit_transform(X_train_prep)
        X_train_te = self.target_encoder.fit_transform(X_train_ohe, y_train_aligned)
        X_train_scaled = self.scaler.fit_transform(X_train_te)

        return X_train_scaled, y_train_aligned

    def transform(self, X):
        X_prep = self.preprocessor.transform(X)
        X_ohe = self.ohe.transform(X_prep)
        X_te = self.target_encoder.transform(X_ohe)
        X_scaled = self.scaler.transform(X_te)
        return X_scaled
    
    def evaluate(self, X, y):
        X_transformed = self.transform(X)
        y_aligned = y.loc[X_transformed.index]
        return self.trainer.evaluate(X_transformed, y_aligned)
    
    def predict(self, X):
        X_transformed = self.transform(X)
        return self.trainer.predict(X_transformed)