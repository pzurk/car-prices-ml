import pandas as pd

import pandas as pd


FUEL_OPTIONS = [
    "Gasoline",
    "Diesel",
    "LPG",
    "Hybrid",
    "Electric",
]

PROVINCE_OPTIONS = [
    "Mazowieckie",
    "Śląskie",
    "Wielkopolskie",
    "Małopolskie",
    "Dolnośląskie",
    "Łódzkie",
    "Pomorskie",
    "Kujawsko-pomorskie",
    "Lubelskie",
    "Zachodniopomorskie",
    "Podkarpackie",
    "Świętokrzyskie",
    "Warmińsko-mazurskie",
    "Lubuskie",
    "Podlaskie",
    "Opolskie",
]

CITY_OPTIONS = [
    "Warszawa",
    "Łódź",
    "Kraków",
    "Wrocław",
    "Poznań",
    "Gdańsk",
    "Katowice",
    "Lublin",
    "Radom",
    "Szczecin",
    "Piaseczno",
    "Płock",
    "Częstochowa",
    "Bydgoszcz",
    "Białystok",
    "Chorzów",
    "Gdynia",
    "Kielce",
    "Rzeszów",
    "Olsztyn",
    "other"
]

def build_options_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["generation_name"] = df["generation_name"].fillna("unknown")

    options_df = (
        df[["mark", "model", "generation_name"]]
        .dropna(subset=["mark", "model"])
        .drop_duplicates()
        .sort_values(["mark", "model", "generation_name"])
        .reset_index(drop=True)
    )
    return options_df


def get_marks(options_df: pd.DataFrame) -> list[str]:
    return sorted(options_df["mark"].dropna().unique().tolist())


def get_models(options_df: pd.DataFrame, selected_mark: str) -> list[str]:
    models = options_df.loc[
        options_df["mark"] == selected_mark, "model"
    ].dropna().unique().tolist()

    return sorted(models)


def get_generations(
    options_df: pd.DataFrame,
    selected_mark: str,
    selected_model: str
) -> list[str]:
    generations = options_df.loc[
        (options_df["mark"] == selected_mark) &
        (options_df["model"] == selected_model),
        "generation_name"
    ].unique().tolist()

    return sorted(generations)


def get_year_range(
    df: pd.DataFrame,
    selected_mark: str,
    selected_model: str,
    selected_generation: str
) -> tuple[int, int]:
    df = df.copy()
    df["generation_name"] = df["generation_name"].fillna("unknown")

    filtered = df.loc[
        (df["mark"] == selected_mark) &
        (df["model"] == selected_model) &
        (df["generation_name"] == selected_generation),
        "year"
    ].dropna()

    if filtered.empty:
        raise ValueError(
            f"Brak lat dla: {selected_mark} / {selected_model} / {selected_generation}"
        )

    min_year = int(filtered.min())
    max_year = int(filtered.max())

    return min_year, max_year


if __name__ == "__main__":
    df = pd.read_csv("data/Car_Prices_Poland_Kaggle.csv")

    options_df = build_options_df(df)

    print("Marki:", get_marks(options_df)[:10])

    selected_mark = "bmw"
    print(get_models(options_df, selected_mark))

    selected_model = "seria-3"
    print(get_generations(options_df, selected_mark, selected_model))

    selected_generation = "gen-e90-2005-2012"
    print(get_year_range(df, selected_mark, selected_model, selected_generation))

