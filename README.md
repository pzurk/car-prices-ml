# Car Prices ML

End-to-end machine learning project for predicting used car prices in Poland.  
The repository includes data cleaning, feature engineering, model training, cross-validation, hyperparameter tuning, artifact saving, and a Streamlit app for interactive predictions.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Streamlit

## Dataset

The project uses the dataset `data/Car_Prices_Poland_Kaggle.csv`.

Target variable:
- `price`

Input features:
- `mark`
- `model`
- `generation_name`
- `year`
- `mileage`
- `vol_engine`
- `fuel`
- `city`
- `province`

## Pipeline Overview

The training pipeline includes:
- raw data cleaning
- feature engineering
- one-hot encoding for selected categorical features
- target encoding for model-generation information
- standard scaling
- model comparison with cross-validation
- hyperparameter tuning with GridSearchCV
- final evaluation on a holdout test set
- model training and evaluation

## Evaluation metrics:
- MAE
- RMSE
- R²

