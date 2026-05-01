
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
import os

from src.preprocessing.preprocessing import DataPreprocessor
from src.preprocessing.ohe_encoding import OHEEncoder
from src.preprocessing.target_encoding_model_generation import ModelGenerationTargetEncoder
from src.preprocessing.standard_scaling import StandardScalerTransformer 

from src.training.model_trainer import ModelTrainer
from src.training.training_pipeline import TrainingPipeline
from src.training.cross_validation import run_cross_validation
from src.training.grid_search import run_model_search, tune_best_model, get_model_and_param_grid

if __name__=='__main__':
    df = pd.read_csv("data/Car_Prices_Poland_Kaggle.csv")

    preprocessor = DataPreprocessor()
    df = preprocessor.clean_data(df)

    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_search_result = run_model_search(X_train, y_train)

    print(model_search_result)

    best_model_name = model_search_result.iloc[0]["model_name"]
    print(f"Best model name: {best_model_name}")

    tuning_results = tune_best_model(
        model_name = best_model_name,
        X_train = X_train,
        y_train = y_train,
        X_test=X_test,
        y_test=y_test
    )

    print("------  Final results ------")
    print("Best params:", tuning_results["best_params"])
    print("Best CV score:", tuning_results["best_cv_score"])
    print("Test metrics:", tuning_results["test_metrics"])

    best_model = tuning_results["best_model"]

    print(tuning_results["best_model"])
    print(tuning_results["best_model"].get_params())
    print(tuning_results["best_params"])

    final_pipeline = TrainingPipeline(model=best_model)
    final_pipeline.fit(X_train, y_train)

    final_pipeline.preprocessor.save("artifacts/preprocessor.pkl")
    final_pipeline.ohe.save("artifacts/ohe_encoder.pkl")
    final_pipeline.target_encoder.save("artifacts/model_generation_target_encoder.pkl")
    final_pipeline.scaler.save("artifacts/standard_scaler.pkl")
    final_pipeline.trainer.save("artifacts/model.pkl")
    


   
