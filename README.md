# 🚗 Car Price Prediction with Machine Learning

**CodeAlpha Data Science Internship — Task 3**

A regression project that predicts the **selling price of a used vehicle (in lakhs INR)** from
its present showroom price, age, kilometres driven, fuel type, transmission, brand and more.

## 📌 Objectives
- Collect car-related features (brand, price, mileage, age, ...)
- Handle data preprocessing, feature engineering and model evaluation
- Train regression models to predict car prices
- Use Pandas, Scikit-learn and Matplotlib for the workflow

## 📂 Project Structure
```
CodeAlpha_CarPricePrediction/
├── car_price_prediction.py      # Full pipeline: EDA -> features -> models -> evaluation
├── car_features.py              # Feature engineering (shared by training and prediction)
├── predict_price.py             # Estimate the price of a new vehicle from the command line
├── car_data.csv                 # Dataset
├── car_price_model.joblib       # Trained model
├── model_comparison.csv         # CV and test metrics for every model
├── 01_...06_*.png               # EDA and evaluation plots
├── requirements.txt
└── README.md
```

## 📊 Dataset
The CarDekho used-vehicle dataset (Kaggle, 301 rows, 299 after removing 2 duplicates). No missing values.

| Column | Description |
|---|---|
| `Car_Name` | Vehicle model name |
| `Year` | Year of manufacture (2003–2018) |
| `Selling_Price` | **Target** — price it sold for (lakhs INR) |
| `Present_Price` | Current ex-showroom price of the model (lakhs INR) |
| `Driven_kms` | Kilometres driven |
| `Fuel_Type` | Petrol / Diesel / CNG |
| `Selling_type` | Dealer / Individual |
| `Transmission` | Manual / Automatic |
| `Owner` | Number of previous owners |

> The data contains **198 cars and 101 two-wheelers** (motorcycles and scooters), which differ hugely in
> price (average 6.6 vs 0.64 lakhs). This is handled with a `Vehicle_Type` feature.

## 🔬 Methodology
1. **Cleaning** — removed duplicates, checked missing values and types.
2. **EDA** — price distribution (right-skewed), price vs. present price / age / fuel type, correlation heatmap.
3. **Feature engineering**
   - `Car_Age` = 2018 − Year (the dataset's latest year)
   - `Brand` extracted from the model name (e.g. *swift → maruti*, *Bajaj Pulsar → bajaj*); rare brands are grouped automatically
   - `Vehicle_Type` (Car / Two-wheeler)
   - `Kms_per_Year` (usage intensity) and log transforms of price and kilometres
4. **Preprocessing** — `StandardScaler` for numeric and `OneHotEncoder` for categorical features, inside a
   scikit-learn `Pipeline` (no data leakage). The target is **log-transformed** because prices are skewed and
   converted back to lakhs for all reported metrics.
5. **Models** — baseline (mean), Linear, Ridge, Lasso, Random Forest, Gradient Boosting; the tree models are
   also tuned with `GridSearchCV`.
6. **Selection & evaluation** — models are ranked by **5-fold cross-validation on the training set only**;
   the winner is then evaluated once on a held-out 20% test set (60 vehicles).

## 📈 Results

| Model | CV R² | Test R² | Test MAE (lakhs) | Test RMSE (lakhs) |
|---|---|---|---|---|
| **Lasso (selected)** | **0.953** | 0.897 | 0.913 | 1.631 |
| Linear Regression | 0.953 | 0.901 | 0.899 | 1.598 |
| Ridge | 0.951 | 0.899 | 0.903 | 1.615 |
| Gradient Boosting (tuned) | 0.909 | 0.878 | 0.852 | 1.777 |
| Gradient Boosting | 0.896 | 0.812 | 1.028 | 2.204 |
| Random Forest (tuned) | 0.895 | 0.609 | 1.345 | 3.176 |
| Random Forest | 0.890 | 0.604 | 1.334 | 3.196 |
| Baseline (mean) | −0.098 | −0.093 | 3.396 | 5.307 |

**Selected model: Lasso** — R² = 0.90 and a mean absolute error of about **0.91 lakhs (~₹91,000)** on unseen data,
versus 3.40 lakhs for the naive baseline.

![Actual vs Predicted](05_actual_vs_predicted.png)
![Model Comparison](04_model_comparison.png)

### 💡 Key Insights
- **Present price is by far the strongest predictor** (correlation 0.88), followed by the vehicle's age, then fuel type.
- **Simple linear models beat tree ensembles here.** Selling price is almost proportional to present price, and
  with only ~300 rows (few of them expensive cars) trees cannot extrapolate to high-priced models.
  The Random Forest's weak test score comes mostly from a handful of expensive cars.
- **The biggest errors are expensive cars** — e.g. a Fortuner (actual 33 lakhs, predicted 26) and some old
  Corolla/Camry listings sold far below what their present price suggests. Prices of premium cars are noisy.
- Lasso and Linear Regression are statistically tied (identical CV score), so the choice between them is not meaningful.
- With only 60 test samples, a few outliers move the test metrics noticeably, so cross-validation scores are the more reliable guide.

### ⚠️ Limitations
- Small dataset (299 rows); predictions are least reliable for rare or expensive models.
- Prices are from the 2018 market, so the model gives 2018-era estimates and is not suited to current prices.
- Cars and two-wheelers are mixed together; a separate model per vehicle type could improve accuracy.

## 🚀 How to Run
```bash
git clone https://github.com/unknownjoel101-stack/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python car_price_prediction.py                 # train, tune, evaluate, save plots + model
python predict_price.py "swift" 2014 6.5 45000 Petrol Dealer Manual 0
```
Example output: `Estimated selling price: 4.00 lakhs (about Rs 399,513)`

Arguments: `car_name year present_price_lakhs kms_driven fuel seller_type transmission owners`

## 🛠 Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib

## 👤 Author
**<Joel Gaikwad>** — CodeAlpha Data Science Intern
[LinkedIn](https://linkedin.com/in/<your-profile>) · [GitHub](https://github.com/unknownjoel101-stack)

#CodeAlpha #DataScience #MachineLearning #CarPricePrediction
