"""
Estimate the selling price of a used vehicle with the trained model.

Usage:
    python predict_price.py <car_name> <year> <present_price_lakhs> <kms_driven> \
                            <fuel: Petrol|Diesel|CNG> <seller: Dealer|Individual> \
                            <transmission: Manual|Automatic> <owners>

Example:
    python predict_price.py "swift" 2014 6.5 45000 Petrol Dealer Manual 0
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

import car_features  # noqa: F401  (needed so joblib can load the pipeline)
from car_features import RAW_COLUMNS, REFERENCE_YEAR

MODEL_PATH = Path(__file__).resolve().parent / "car_price_model.joblib"


def main() -> None:
    if len(sys.argv) != 9:
        sys.exit(__doc__)
    if not MODEL_PATH.exists():
        sys.exit("Model not found. Run `python car_price_prediction.py` first.")

    name, year, present, kms, fuel, seller, trans, owner = sys.argv[1:]
    row = pd.DataFrame([[name, int(year), float(present), float(kms), fuel,
                         seller, trans, int(owner)]], columns=RAW_COLUMNS)
    if int(year) > REFERENCE_YEAR:
        print(f"Note: the training data ends at {REFERENCE_YEAR}; newer cars "
              "are treated as brand new.")
    price = joblib.load(MODEL_PATH).predict(row)[0]
    print(f"Estimated selling price: {price:.2f} lakhs "
          f"(about Rs {price * 1e5:,.0f})")


if __name__ == "__main__":
    main()
