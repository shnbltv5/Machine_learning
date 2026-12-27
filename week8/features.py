import pandas as pd
import numpy as np


def prepare_features(df):
    # Бастапқы кестені өзгертпеу үшін көшірмесімен жұмыс істейміз
    df = df.copy()

    # 1) wage бағанынан log_wage жасау
    df["log_wage"] = np.log(df["wage"])

    # 2) gender мен union бағандарын 0/1-ге айналдыру
    df["gender"] = df["gender"].map({"male": 0, "female": 1})
    df["union"] = df["union"].map({"no": 0, "yes": 1})

    # 3) education мен age бағандарын стандарттау: z = (x - орташа) / стд
    for col in ["education", "age"]:
        df[col + "_z"] = (df[col] - df[col].mean()) / df[col].std()

    # 4) occupation бағанын One-Hot кодтау (drop_first=True)
    dummies = pd.get_dummies(df["occupation"], prefix="occ", drop_first=True, dtype=int)
    df = pd.concat([df, dummies], axis=1)

    # 5) Бастапқы бағандарды алып тастап, жаңа кестені қайтару
    df = df.drop(columns=["wage", "education", "age", "occupation"])
    return df
