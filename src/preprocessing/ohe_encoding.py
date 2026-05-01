import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder


class OHEEncoder:
    def __init__(self):
        self.mark_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.fuel_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.city_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.province_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def fit(self, df):
        df = df.copy()

        self.mark_encoder.fit(df[["mark"]])
        self.fuel_encoder.fit(df[["fuel"]])
        self.city_encoder.fit(df[["city_top20"]])
        self.province_encoder.fit(df[["province"]])

        return self    
    
    def transform(self, df):
        df = df.copy()

        mark_encoded = self.mark_encoder.transform(df[["mark"]])
        mark_encoded_df = pd.DataFrame(
            mark_encoded,
            columns=self.mark_encoder.get_feature_names_out(["mark"]),
            index=df.index
        )
        df = pd.concat([df.drop(columns=["mark"]), mark_encoded_df], axis=1)

        fuel_encoded = self.fuel_encoder.transform(df[["fuel"]])
        fuel_encoded_df = pd.DataFrame(
            fuel_encoded,
            columns=self.fuel_encoder.get_feature_names_out(["fuel"]),
            index=df.index
        )
        df = pd.concat([df.drop(columns=["fuel"]), fuel_encoded_df], axis=1)

        city_encoded = self.city_encoder.transform(df[["city_top20"]])
        city_encoded_df = pd.DataFrame(
            city_encoded,
            columns=self.city_encoder.get_feature_names_out(["city_top20"]),
            index=df.index
        )
        df = pd.concat([df.drop(columns=["city_top20"]), city_encoded_df], axis=1)

        province_encoded = self.province_encoder.transform(df[["province"]])
        province_encoded_df = pd.DataFrame(
            province_encoded,
            columns=self.province_encoder.get_feature_names_out(["province"]),
            index=df.index
        )
        df = pd.concat([df.drop(columns=["province"]), province_encoded_df], axis=1)

        return df

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)
    
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)