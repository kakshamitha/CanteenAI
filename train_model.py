
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA_PATH = "data/hostel_food_waste.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

print("DATASET SHAPE:", df.shape)
print("DATE RANGE:", df["date"].min().date(), "to", df["date"].max().date())


# --------------------------------------------------
# 2. DEFINE FEATURES
# --------------------------------------------------

categorical_features = [
    "meal_category",
    "menu_name"
]

numerical_features = [
    "residents_present",
    "advance_bookings",
    "day_of_week",
    "weekend_flag",
    "exam_flag",
    "vacation_flag",
    "festival_flag",
    "special_event_flag",
    "temperature_c",
    "rain_index",
    "menu_popularity_score"
]

target = "food_consumed_kg"

# Model A: all existing features
features_a = categorical_features + numerical_features

# Model B: remove advance_bookings
features_b = categorical_features + [
    feature for feature in numerical_features
    if feature != "advance_bookings"
]


# --------------------------------------------------
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

unique_dates = sorted(df["date"].unique())

split_index = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_index]

train_df = df[df["date"] < split_date].copy()
test_df = df[df["date"] >= split_date].copy()

print("\nCHRONOLOGICAL SPLIT")
print("Training dates:", train_df["date"].min().date(),
      "to", train_df["date"].max().date())
print("Testing dates:", test_df["date"].min().date(),
      "to", test_df["date"].max().date())
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))


# --------------------------------------------------
# 4. RANDOM FOREST SETTINGS
# Same settings as the existing model
# --------------------------------------------------

rf_settings = {
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs": -1
}


# --------------------------------------------------
# 5. FUNCTION TO BUILD AND TEST A MODEL
# --------------------------------------------------

def train_and_evaluate(
    model_name,
    features,
    include_bookings,
    estimator=None,
    save_filename=None
):

    categorical = categorical_features.copy()

    numerical = [
        feature for feature in features
        if feature not in categorical
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical
            ),
            (
                "num",
                "passthrough",
                numerical
            )
        ]
    )

    # Use Random Forest by default to preserve the original experiments
    if estimator is None:
        estimator = RandomForestRegressor(**rf_settings)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]
    )

    X_train = train_df[features]
    y_train = train_df[target]

    X_test = test_df[features]
    y_test = test_df[target]

    print(f"\n{'=' * 50}")
    print("TRAINING:", model_name)
    print("=" * 50)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))

    # Show feature importance when supported by the algorithm
    fitted_model = pipeline.named_steps["model"]

    if hasattr(fitted_model, "feature_importances_"):

        preprocessor_fitted = pipeline.named_steps["preprocessor"]
        feature_names = preprocessor_fitted.get_feature_names_out()

        importance = sorted(
            zip(feature_names, fitted_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True
        )

        print("\nTOP 10 FEATURE IMPORTANCES:")

        for feature, value in importance[:10]:
            print(f"{feature}: {value:.4f}")

    # Preserve the original model filenames unless a new one is specified
    if save_filename is not None:
        save_path = os.path.join(MODEL_DIR, save_filename)

    elif include_bookings:
        save_path = os.path.join(
            MODEL_DIR,
            "hostel_rf_with_bookings_experiment.joblib"
        )

    else:
        save_path = os.path.join(
            MODEL_DIR,
            "hostel_rf_attendance_experiment.joblib"
        )

    joblib.dump(pipeline, save_path)
    print("\nSaved model:", save_path)

    return {
        "Model": model_name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 4)
    }


   

# --------------------------------------------------
# 6. TRAIN RANDOM FOREST EXPERIMENTS
# --------------------------------------------------

results = []

results.append(
    train_and_evaluate(
        "Random Forest - With Advance Bookings",
        features_a,
        True
    )
)

results.append(
    train_and_evaluate(
        "Random Forest - Without Advance Bookings",
        features_b,
        False
    )
)


# --------------------------------------------------
# 7. COMPARE FOUR ML ALGORITHMS
# WITHOUT ADVANCE BOOKINGS
# --------------------------------------------------

algorithms = {
    "Random Forest": RandomForestRegressor(
        **rf_settings
    ),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42,
        max_depth=10
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

for name, algorithm in algorithms.items():

    results.append(
        train_and_evaluate(
            name,
            features_b,
            False,
            estimator=algorithm,
            save_filename=f"{name.lower().replace(' ', '_')}_experiment.joblib"
        )
    )


# --------------------------------------------------
# 8. FINAL MODEL COMPARISON
# --------------------------------------------------

print("\n\n")
print("=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="MAE"
).reset_index(drop=True)

print(comparison.to_string(index=False))

comparison.to_csv(
    os.path.join(MODEL_DIR, "model_comparison.csv"),
    index=False
)

print("\nComparison saved to models/model_comparison.csv")
print("\nAll experiments completed successfully!")
