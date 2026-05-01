import pandas as pd
import streamlit as st

from options import *
from src.preprocessing.preprocessing import DataPreprocessor
from src.preprocessing.ohe_encoding import OHEEncoder
from src.preprocessing.standard_scaling import StandardScalerTransformer
from src.preprocessing.target_encoding_model_generation import ModelGenerationTargetEncoder
from src.training.model_trainer import ModelTrainer


def load_raw_data():
    df = pd.read_csv("data/Car_Prices_Poland_Kaggle.csv")
    preprocessor = DataPreprocessor()
    df = preprocessor.clean_data(df)
    return df

def load_artifacts():
    preprocessor = DataPreprocessor.load("artifacts/preprocessor.pkl")
    ohe_encoder = OHEEncoder.load("artifacts/ohe_encoder.pkl")
    standard_scaler = StandardScalerTransformer.load("artifacts/standard_scaler.pkl")
    target_encoder = ModelGenerationTargetEncoder.load("artifacts/model_generation_target_encoder.pkl")
    model = ModelTrainer.load("artifacts/model.pkl")
    return preprocessor, ohe_encoder, standard_scaler, target_encoder, model


st.set_page_config(page_title="Car Price Predictor", layout="centered")

st.title("Car price prediction")

df = load_raw_data()
options_df = build_options_df(df)

preprocessor, ohe_encoder, standard_scaler, target_encoder, model = load_artifacts()

marks = get_marks(options_df)
selected_mark = st.selectbox("Mark", marks)

models = get_models(options_df, selected_mark)
selected_model = st.selectbox("Model", models)

generations = get_generations(options_df, selected_mark, selected_model)
selected_generation = st.selectbox("Generation", generations)

min_year, max_year = get_year_range(df,selected_mark, selected_model, selected_generation)

selected_year = st.slider("Year", min_value=min_year, max_value=max_year, value=max_year)

selected_mileage = st.number_input("Milleage", min_value=0, value=50000, step=1000)

selected_vol_engine = st.number_input("Engine capacity (cm³)", min_value=0, max_value=10000, value=1600, step=100)

selected_fuel = st.selectbox("Fuel type", FUEL_OPTIONS)
selected_city = st.selectbox("City", CITY_OPTIONS)
selected_province = st.selectbox("Province", PROVINCE_OPTIONS)

input_data = {
    "mark": selected_mark,
    "model": selected_model,
    "generation_name": selected_generation,
    "year": selected_year,
    "mileage": selected_mileage,
    "vol_engine": selected_vol_engine,
    "fuel": selected_fuel,
    "city": selected_city,
    "province": selected_province,
}

st.subheader("Input data")
st.write(input_data)

if st.button("Predict price"):
    try:
        input_df = pd.DataFrame([input_data])

        input_df = preprocessor.transform(input_df)
        input_df = ohe_encoder.transform(input_df)
        input_df = target_encoder.transform(input_df)
        input_df = standard_scaler.transform(input_df)

        prediction = model.predict(input_df)[0]

        st.success("Prediction successful")
        st.metric("Predicted price", f"{prediction:.2f} PLN")

    except Exception as e:
        st.error(f"Error during prediction: {e}")