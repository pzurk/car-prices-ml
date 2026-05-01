import pandas as pd
import numpy as np
import pickle

RARE_PROVINCES = [
    "Moravian-Silesian Region", "Berlin", "Wiedeń",
    "Niedersachsen", "(", "Trenczyn", "Nordrhein-Westfalen"
]

DATASET_YEAR = 2022

class DataPreprocessor:
    def __init__(self, top_n_cities=20):
        self.top_n_cities = top_n_cities
        self.top_cities_ = None

    def clean_data(self, df):
        df = df.copy()

        df = df.loc[~df["province"].isin(RARE_PROVINCES)]

        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        df = df.loc[df["fuel"] != "CNG"]

        return df

    def fit(self, df):
        df = df.copy()

        city_series = df["city"].fillna("unknown")
        self.top_cities_ = (
            city_series.value_counts()
            .nlargest(self.top_n_cities)
            .index
            .tolist()
        )

        return self

    def transform(self, df):
        df = df.copy()

        df["generation_name"] = df["generation_name"].fillna("unknown")
        df["model_generation"] = df["model"] + "_" + df["generation_name"]

        df["car_age"] = DATASET_YEAR - df["year"]
        df["mileage_per_year"] = np.where(
            df["car_age"] == 0,
            df["mileage"],
            df["mileage"] / df["car_age"]
        )

        df["city"] = df["city"].fillna("unknown")
        df["city_top20"] = df["city"].apply(
            lambda x: x if x in self.top_cities_ else "other"
        )

        df = df.drop(columns=["model", "generation_name", "year", "mileage", "city"])

        return df

    def fit_transform(self, df):
        self.fit(df)
        df = self.transform(df)
        return df
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)