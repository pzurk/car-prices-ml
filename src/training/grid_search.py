import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.training.cross_validation import run_cross_validation
from src.training.training_pipeline import TrainingPipeline

def run_model_search(X, y):
    models = {
        "decision_tree": DecisionTreeRegressor(random_state=42),
        "random_forest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "knn": KNeighborsRegressor(),
        "extra_trees": ExtraTreesRegressor(),
        "xgb": XGBRegressor(),
    }

    results = []

    for model_name, model in models.items():
        cv_results = run_cross_validation(
            X=X,
            y=y,
            n_splits=5,
            random_state=42,
            model=model
        )

        result_row = {
            "model_name": model_name,
            "mean_mae": cv_results["MAE"].mean(),
            "mean_rmse": cv_results["RMSE"].mean(),
            "mean_r2": cv_results["R2"].mean(),
            "std_mae": cv_results["MAE"].std(),
            "std_rmse": cv_results["RMSE"].std(),
            "std_r2": cv_results["R2"].std(),
        }

        results.append(result_row)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="mean_rmse", ascending=True).reset_index(drop=True)

    return results_df

def get_model_and_param_grid(model_name):
    if model_name == "decision_tree":
        model = DecisionTreeRegressor(random_state=42)
        param_grid = {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
        return model, param_grid
    
    if model_name == "random_forest":
        model = RandomForestRegressor(random_state=42, n_jobs=1)
        param_grid = {
            "model__n_estimators": [105, 200],
            "model__max_depth": [None],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        }
        return model, param_grid
    
    if model_name == "gradient_boosting":
        model = GradientBoostingRegressor(random_state=42)
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
        }
        return model, param_grid
    
    if model_name == "knn":
        model = KNeighborsRegressor()
        param_grid = {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        }
        return model, param_grid
    
    if model_name == "extra_trees":
        model = ExtraTreesRegressor(random_state=42, n_jobs=-1)
        param_grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        }
        return model, param_grid
    
    if model_name == "xgb":
        model = XGBRegressor(random_state=42, n_jobs=-1)
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [4, 6, 8],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        }
        return model, param_grid
    
    raise ValueError(f"param_grid not defined for: {model_name}")
    
# def prepare_data_for_model_tuning(X_train, y_train, X_test, y_test):
#     pipeline = TrainingPipeline()

#     X_train_final, y_train_final = pipeline.fit_preprocessors(X_train, y_train)
#     X_test_final = pipeline.transform(X_test)
#     y_test_final = y_test.loc[X_test_final.index]

#     return X_train_final, y_train_final, X_test_final, y_test_final

def tune_best_model(model_name, X_train, y_train, X_test, y_test):
    model, param_grid = get_model_and_param_grid(model_name)

    pipeline = TrainingPipeline(model=model)
    
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_pipeline = grid.best_estimator_

    best_params = {
        key.removeprefix("model__"): value
        for key, value in grid.best_params_.items()
    }

    test_metrics = best_pipeline.evaluate(X_test, y_test)

    return {
        "best_model": best_pipeline.model,
        "best_params": best_params,
        "best_cv_score": grid.best_score_,
        "test_metrics": test_metrics,
    }
