"""
Feature engineering shared by training (car_price_prediction.py) and
prediction (predict_price.py).

It lives in its own module so the trained pipeline can be loaded with joblib
from any script.
"""

import numpy as np
import pandas as pd

# The dataset covers cars sold up to 2018, so age is measured relative to 2018
REFERENCE_YEAR = 2018

# Model name -> brand for the cars in the dataset (names are lowercase)
CAR_BRANDS = {
    "maruti": ["800", "alto 800", "alto k10", "ciaz", "dzire", "ertiga",
               "ignis", "baleno", "omni", "ritz", "s cross", "swift", "sx4",
               "vitara brezza", "wagon r"],
    "honda": ["amaze", "brio", "city", "jazz"],
    "toyota": ["camry", "corolla", "corolla altis", "etios cross", "etios g",
               "etios gd", "etios liva", "fortuner", "innova", "land cruiser"],
    "hyundai": ["creta", "elantra", "eon", "grand i10", "i10", "i20",
                "verna", "xcent"],
}
MODEL_TO_BRAND = {m: b for b, models in CAR_BRANDS.items() for m in models}

NUMERIC_FEATURES = ["Present_Price_log", "Kms_log", "Car_Age", "Kms_per_Year",
                    "Owner"]
CATEGORICAL_FEATURES = ["Fuel_Type", "Selling_type", "Transmission",
                        "Vehicle_Type", "Brand"]
RAW_COLUMNS = ["Car_Name", "Year", "Present_Price", "Driven_kms", "Fuel_Type",
               "Selling_type", "Transmission", "Owner"]


def _brand(name: str) -> str:
    name = str(name).strip()
    low = name.lower()
    if low in MODEL_TO_BRAND:                       # a car model
        return MODEL_TO_BRAND[low]
    if low.startswith("hero"):                      # "Hero Honda ..." is Hero
        return "hero"
    if low.startswith("royal enfield"):
        return "royal enfield"
    if low.startswith("activa"):
        return "honda"
    return low.split()[0]                           # first word = brand


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw dataset columns into model-ready features."""
    out = pd.DataFrame(index=df.index)
    age = (REFERENCE_YEAR - df["Year"]).clip(lower=0)

    out["Car_Age"] = age
    out["Present_Price_log"] = np.log1p(df["Present_Price"])
    out["Kms_log"] = np.log1p(df["Driven_kms"])
    out["Kms_per_Year"] = df["Driven_kms"] / (age + 1)
    out["Owner"] = df["Owner"]

    # In this dataset cars have lowercase names, two-wheelers start uppercase
    names = df["Car_Name"].astype(str).str.strip()
    out["Vehicle_Type"] = np.where(names.str[0].str.isupper(),
                                   "Two-wheeler", "Car")
    out["Brand"] = names.map(_brand)

    for col in ["Fuel_Type", "Selling_type", "Transmission"]:
        out[col] = df[col]
    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
