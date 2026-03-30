import pandas as pd
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import json

# ── LOAD DATA ──────────────────────────────────────────────
coffee_df = pd.read_csv("PinkCoffeeSalesMarchOct2025.csv", skiprows=1)
croissant_df = pd.read_csv("PinkCroissantSalesMarchOct2025.csv")

# ── CLEAN COLUMN NAMES ─────────────────────────────────────
coffee_df.columns = ["Date", "Cappuccino", "Americano"]
croissant_df.columns = ["Date", "Croissant"]

# ── FIX DATES ──────────────────────────────────────────────
coffee_df["Date"] = pd.to_datetime(coffee_df["Date"], dayfirst=True)
croissant_df["Date"] = pd.to_datetime(croissant_df["Date"], dayfirst=True)

# ── FEATURE ENGINEERING ────────────────────────────────────
for df in [coffee_df, croissant_df]:
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["rolling_7"] = df.iloc[:, 1].rolling(7).mean()
    df["rolling_14"] = df.iloc[:, 1].rolling(14).mean()
    df["rolling_28"] = df.iloc[:, 1].rolling(28).mean()
    df["season"] = df["Date"].dt.month.map({12:1,1:1,2:1,3:2,4:2,5:2,6:3,7:3,8:3,9:4,10:4,11:4})
    df["is_weekend"] = df["Date"].dt.dayofweek.isin([5,6]).astype(int)

print("✅ Data cleaned and features added!")

# ── PROPHET FUNCTION ───────────────────────────────────────
def run_prophet(df, date_col, value_col, training_weeks=6):
    cutoff = df[date_col].max() - pd.Timedelta(weeks=training_weeks)
    train = df[df[date_col] >= cutoff][[date_col, value_col]].copy()
    train.columns = ["ds", "y"]

    model = Prophet(weekly_seasonality=True, daily_seasonality=False)
    model.fit(train)

    future = model.make_future_dataframe(periods=28)
    forecast = model.predict(future)

    predictions = forecast[["ds", "yhat"]].tail(28)
    predictions.columns = ["Date", "Predicted"]
    predictions["Predicted"] = predictions["Predicted"].round().astype(int)

    eval_data = train.tail(14)
    eval_forecast = forecast[forecast["ds"].isin(eval_data["ds"])]
    mae = mean_absolute_error(eval_data["y"], eval_forecast["yhat"])
    rmse = np.sqrt(mean_squared_error(eval_data["y"], eval_forecast["yhat"]))
    mape = (abs((eval_data["y"].values - eval_forecast["yhat"].values) / eval_data["y"].values)).mean() * 100

    return predictions, round(mae,2), round(rmse,2), round(mape,2)

# ── EXPONENTIAL SMOOTHING FUNCTION ─────────────────────────
def run_exp_smoothing(df, date_col, value_col, training_weeks=6):
    cutoff = df[date_col].max() - pd.Timedelta(weeks=training_weeks)
    train = df[df[date_col] >= cutoff][value_col].values

    model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7)
    fit = model.fit()
    predictions = fit.forecast(28)
    predictions = [max(0, round(p)) for p in predictions]

    eval_actual = train[-14:]
    eval_pred = fit.fittedvalues[-14:]
    mae = mean_absolute_error(eval_actual, eval_pred)
    rmse = np.sqrt(mean_squared_error(eval_actual, eval_pred))
    mape = (abs((eval_actual - eval_pred) / eval_actual)).mean() * 100

    return predictions, round(mae,2), round(rmse,2), round(mape,2)

# ── RUN MODELS FOR ALL TRAINING PERIODS ────────────────────
results = []

for weeks in [4, 5, 6, 7, 8]:
    print(f"\n🔮 Training period: {weeks} weeks")

    p_pred, p_mae, p_rmse, p_mape = run_prophet(croissant_df, "Date", "Croissant", weeks)
    e_pred, e_mae, e_rmse, e_mape = run_exp_smoothing(croissant_df, "Date", "Croissant", weeks)
    cp_pred, cp_mae, cp_rmse, cp_mape = run_prophet(coffee_df, "Date", "Cappuccino", weeks)
    ce_pred, ce_mae, ce_rmse, ce_mape = run_exp_smoothing(coffee_df, "Date", "Cappuccino", weeks)
    ap_pred, ap_mae, ap_rmse, ap_mape = run_prophet(coffee_df, "Date", "Americano", weeks)
    ae_pred, ae_mae, ae_rmse, ae_mape = run_exp_smoothing(coffee_df, "Date", "Americano", weeks)

    print(f"  Croissant Prophet     → MAE: {p_mae}, RMSE: {p_rmse}, MAPE: {p_mape}%, Accuracy: {round(100-p_mape,2)}%")
    print(f"  Croissant Exp Smooth  → MAE: {e_mae}, RMSE: {e_rmse}, MAPE: {e_mape}%, Accuracy: {round(100-e_mape,2)}%")
    print(f"  Cappuccino Prophet    → MAE: {cp_mae}, RMSE: {cp_rmse}, MAPE: {cp_mape}%, Accuracy: {round(100-cp_mape,2)}%")
    print(f"  Cappuccino Exp Smooth → MAE: {ce_mae}, RMSE: {ce_rmse}, MAPE: {ce_mape}%, Accuracy: {round(100-ce_mape,2)}%")
    print(f"  Americano Prophet     → MAE: {ap_mae}, RMSE: {ap_rmse}, MAPE: {ap_mape}%, Accuracy: {round(100-ap_mape,2)}%")
    print(f"  Americano Exp Smooth  → MAE: {ae_mae}, RMSE: {ae_rmse}, MAPE: {ae_mape}%, Accuracy: {round(100-ae_mape,2)}%")

    results.append({
        "training_weeks": weeks,
        "croissant_prophet":          {"MAE": p_mae,  "RMSE": p_rmse,  "MAPE": p_mape,  "Accuracy": round(100-p_mape,2)},
        "croissant_exp_smoothing":    {"MAE": e_mae,  "RMSE": e_rmse,  "MAPE": e_mape,  "Accuracy": round(100-e_mape,2)},
        "cappuccino_prophet":         {"MAE": cp_mae, "RMSE": cp_rmse, "MAPE": cp_mape, "Accuracy": round(100-cp_mape,2)},
        "cappuccino_exp_smoothing":   {"MAE": ce_mae, "RMSE": ce_rmse, "MAPE": ce_mape, "Accuracy": round(100-ce_mape,2)},
        "americano_prophet":          {"MAE": ap_mae, "RMSE": ap_rmse, "MAPE": ap_mape, "Accuracy": round(100-ap_mape,2)},
        "americano_exp_smoothing":    {"MAE": ae_mae, "RMSE": ae_rmse, "MAPE": ae_mape, "Accuracy": round(100-ae_mape,2)},
    })

# ── EXPORT JSON FOR COMPONENT 3 ────────────────────────────
output = {
    "training_period_comparison": results,
    "default_predictions": {
        "croissant": {
            "prophet": {
                "predictions": p_pred.to_dict(orient="records"),
                "metrics": {"MAE": p_mae, "RMSE": p_rmse, "MAPE": p_mape}
            },
            "exp_smoothing": {
                "predictions": e_pred,
                "metrics": {"MAE": e_mae, "RMSE": e_rmse, "MAPE": e_mape}
            }
        },
        "cappuccino": {
            "prophet": {
                "predictions": cp_pred.to_dict(orient="records"),
                "metrics": {"MAE": cp_mae, "RMSE": cp_rmse, "MAPE": cp_mape}
            },
            "exp_smoothing": {
                "predictions": ce_pred,
                "metrics": {"MAE": ce_mae, "RMSE": ce_rmse, "MAPE": ce_mape}
            }
        },
        "americano": {
            "prophet": {
                "predictions": ap_pred.to_dict(orient="records"),
                "metrics": {"MAE": ap_mae, "RMSE": ap_rmse, "MAPE": ap_mape}
            },
            "exp_smoothing": {
                "predictions": ae_pred,
                "metrics": {"MAE": ae_mae, "RMSE": ae_rmse, "MAPE": ae_mape}
            }
        }
    }
}

with open("predictions_output.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print("\n✅ Done! predictions_output.json saved — send this to Component 3!")

print("\n=== ROLLING AVERAGES (last 5 rows) ===")
print("\nCroissant:")
print(croissant_df[["Date","Croissant","rolling_7","rolling_14","rolling_28"]].tail(5).to_string())
print("\nCappuccino:")
print(coffee_df[["Date","Cappuccino","rolling_7","rolling_14","rolling_28"]].tail(5).to_string())
print("\nAmericano:")
print(coffee_df[["Date","Americano","rolling_7","rolling_14","rolling_28"]].tail(5).to_string())
