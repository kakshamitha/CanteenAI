from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "data" / "hostel_food_waste.csv")
model = joblib.load(BASE / "models" / "gradient_boosting_experiment.joblib")

FEATURES = [
    "meal_category", "menu_name", "residents_present", "day_of_week",
    "weekend_flag", "exam_flag", "vacation_flag", "festival_flag",
    "special_event_flag", "temperature_c", "rain_index",
    "menu_popularity_score",
]

# Same held-out period the app uses on the Model Performance page
df["date"] = pd.to_datetime(df["date"], errors="coerce")
test = df[df["date"] >= pd.Timestamp("2025-08-07")].dropna(subset=["date"]).copy()

pred = np.maximum(model.predict(test[FEATURES]), 0)
actual = test["food_consumed_kg"].values
current_prepared = actual + test["food_wasted_kg"].values


def summarize(name, prepared):
    waste = np.maximum(prepared - actual, 0)
    short = np.maximum(actual - prepared, 0)
    return {
        "Strategy": name,
        "Food prepared (kg)": round(prepared.sum(), 1),
        "Waste (kg)": round(waste.sum(), 1),
        "Waste %": round(waste.sum() / prepared.sum() * 100, 2),
        "Shortage rate %": round((prepared < actual).mean() * 100, 2),
        "Total shortage (kg)": round(short.sum(), 1),
    }


rows = [summarize("Current practice", current_prepared)]
for b in [0.0, 0.05, 0.10, 0.15]:
    rows.append(summarize(f"Model + {int(b * 100)}% buffer", pred * (1 + b)))

result = pd.DataFrame(rows)
result.to_csv(BASE / "data" / "waste_simulation.csv", index=False)
print(f"Test records: {len(test)}")
print(result.to_string(index=False))