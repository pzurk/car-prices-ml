import pandas as pd
from sklearn.model_selection import KFold
from src.training.training_pipeline import TrainingPipeline

def run_cross_validation(X, y, n_splits = 5, random_state = 42, model = None):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []
    print(f"Default random forest params: {model.get_params()}")

    for (train_idx, valid_idx) in kf.split(X):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]
        pipeline = TrainingPipeline(model = model)
        pipeline.fit(X_train, y_train)

        metrics = pipeline.evaluate(X_valid, y_valid)
        results.append(metrics)

    return pd.DataFrame(results)