
import base64
import html
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from attendance import render_attendance_page, get_present_count


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Based Food Wastage Prediction",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# FILE PATHS AND CONSTANTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_experiment.joblib"
DATA_PATH = BASE_DIR / "data" / "hostel_food_waste.csv"
DB_PATH = BASE_DIR / "data" / "canteen_attendance.db"

IMAGE_DIR = BASE_DIR / "images"

MEAL_IMAGES = {
    "Breakfast": "breakfast.jpg",
    "Lunch": "lunch.jpg",
    "Dinner": "dinner.jpg"
}

# Feature order matches the trained Gradient Boosting model.
FEATURES = [
    "meal_category",
    "menu_name",
    "residents_present",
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

DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    :root {
        --green: #176b4b;
        --green-dark: #0f5a3d;
        --green-soft: #eaf6ef;
        --border: #e3ebe5;
        --ink: #172b27;
        --muted: #60756c;
    }

    .stApp {
        background: #f7faf8;
        color: #152c27;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stAppDeployButton"],
    .stAppDeployButton {
        display: none;
    }

    .block-container {
        padding-top: 3.5rem !important;
        max-width: 1450px;
    }

    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: -0.025em;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--border);
    }

    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin-bottom: .2rem;
    }

    .brand-icon {
        font-size: 2rem;
        line-height: 1;
    }

    .brand-name {
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--ink);
        line-height: 1.1;
    }

    .brand-name span {
        color: var(--green);
    }

    .brand-sub {
        font-size: .85rem;
        color: var(--muted);
    }

    [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        gap: .25rem;
    }

    [data-testid="stSidebar"] .stRadio label {
        padding: .65rem .9rem;
        border-radius: 10px;
        width: 100%;
        cursor: pointer;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
        background: #f0f6f2;
    }

    [data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: #d9f0e2;
        color: var(--green);
        font-weight: 700;
    }

    /* Page header */

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: .6rem;
    }

    .app-header {
        font-size: 2rem;
        font-weight: 800;
        color: var(--ink);
        margin-bottom: .2rem;
        letter-spacing: -0.02em;
    }

    .muted {
        color: var(--muted);
        font-size: .98rem;
    }

    .org-tag {
        white-space: nowrap;
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: .4rem .9rem;
        font-size: .9rem;
        color: var(--ink);
    }

    /* Cards */

    .section-label {
        padding: .8rem 1.1rem;
        background: var(--green-soft);
        color: var(--green-dark);
        font-weight: 700;
        border-radius: 12px 12px 0 0;
        border: 1px solid var(--border);
        border-bottom: 0;
        margin: .5rem 0 0;
    }

    div[data-testid="stForm"] {
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 0 0 14px 14px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(23,43,39,.04);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        padding: 1rem;
        border-radius: 12px;
    }

    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button {
        background: var(--green);
        color: white;
        border-radius: 10px;
        border: 0;
        padding: .7rem 1rem;
        font-weight: 600;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: var(--green-dark);
        color: white;
    }

    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stDateInput"] input {
        background: #f4f6f5;
        border-radius: 9px;
    }

    /* Prediction result */

    .result-card {
        display: flex;
        align-items: stretch;
        background: #fff;
        border: 1px solid var(--border);
        min-height: 15rem;
        overflow: hidden;
    }

    .result-text {
        flex: 1.15;
        padding: 1.4rem 1.4rem 1.2rem;
    }

    .result-img {
        flex: 1;
        background-size: cover;
        background-position: center;
        min-height: 15rem;
    }

    .result-label {
        color: var(--green);
        font-weight: 600;
        font-size: 1.05rem;
    }

    .result-value {
        color: var(--green-dark);
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1.15;
        margin: .2rem 0;
    }

    .result-sub {
        color: var(--muted);
        font-size: 1rem;
    }

    .result-empty {
        color: var(--muted);
    }

    .note-ok {
        background: var(--green-soft);
        border: 1px solid #cfe7d8;
        border-top: 0;
        border-radius: 0 0 14px 14px;
        padding: .9rem 1.1rem;
        color: var(--ink);
        margin-bottom: 1rem;
    }

    .note-ok b {
        color: var(--green-dark);
    }

    /* Input summary */

    .summary {
        width: 100%;
        border-collapse: collapse;
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 1rem;
    }

    .summary td {
        padding: .6rem 1rem;
        border-bottom: 1px solid #eef3ef;
        font-size: .95rem;
    }

    .summary tr:last-child td {
        border-bottom: 0;
    }

    .summary td:first-child {
        width: 45%;
        color: var(--ink);
        background: #fafcfb;
        border-right: 1px solid #eef3ef;
    }

    /* Sidebar navigation */

    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        justify-content: flex-start;
        text-align: left;
        background: transparent;
        border: none;
        border-radius: 9px;
        color: #35453e;
        font-weight: 500;
        padding: .6rem .9rem;
        gap: .7rem;
    }

    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
        background: #d9f0e2 !important;
        color: #176b4b !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
        background: #f0f6f2;
        color: #176b4b;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND DATASETS
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

model = load_model()
df = load_data()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand"><div class="brand-icon">🍴</div>'
        '<div><div class="brand-name">Canteen<span>AI</span></div>'
        '<div class="brand-sub">Food Demand Prediction</div></div></div>',
        unsafe_allow_html=True
    )

    st.divider()

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Predict Demand"

    navigation = [
        ("Predict Demand", ":material/home:"),
        ("Menu Analysis", ":material/bar_chart:"),
        ("Student Attendance", ":material/assignment:"),
        ("Historical Data", ":material/description:"),
        ("Model Performance", ":material/show_chart:"),
        ("About", ":material/info:")
    ]

    for label, icon_name in navigation:

        active = st.session_state.active_page == label

        if st.button(
            label,
            icon=icon_name,
            key=f"nav_{label}",
            type="primary" if active else "secondary",
            use_container_width=True
        ):
            st.session_state.active_page = label
            st.rerun()

    page = st.session_state.active_page

    st.divider()

    st.caption("College mini-project · Synthetic dataset")


# --------------------------------------------------
# PAGE 1: PREDICT DEMAND
# --------------------------------------------------

if page == "Predict Demand":

    st.markdown(
        '<div class="topbar"><div>'
        '<div class="app-header">AI-Based Food Wastage Prediction '
        'for College Residential Dining Management</div>'
        '<div class="muted">Enter meal and attendance details '
        'to estimate total food demand.</div>'
        '</div><div class="org-tag">🏢 Hostel Mess · Synthetic Demo</div></div>',
        unsafe_allow_html=True
    )

    st.warning(
        "The prediction model is trained on synthetic hostel data. "
        "Attendance is automatically retrieved from the hostel "
        "register. The register contains lunch attendance, so the "
        "same count is used as an estimate for breakfast, lunch, "
        "and dinner. The Gradient Boosting model does not use "
        "advance booking data. Predictions are illustrative and "
        "have not yet been validated using real hostel operations."
    )

    left, right = st.columns(
        [1, 1.15],
        gap="large"
    )

    # ----------------------------------------------
    # LEFT: INPUT DETAILS
    # ----------------------------------------------

    with left:

        st.markdown(
            '<div class="section-label">🗓️ Attendance and Meal Details</div>',
            unsafe_allow_html=True
        )

        meal = st.selectbox(
            "Meal Category",
            ["Breakfast", "Lunch", "Dinner"]
        )

        menus = sorted(
            df.loc[
                df["meal_category"] == meal,
                "menu_name"
            ].dropna().unique().tolist()
        )

        if not menus:
            st.error(f"No menu data available for {meal}.")
            st.stop()

        # Retrieve saved attendance dates from SQLite.
        if not DB_PATH.exists():
            st.error("Attendance database not found.")
            st.stop()

        try:
            with sqlite3.connect(DB_PATH) as conn:

                attendance_dates = pd.read_sql_query(
                    """
                    SELECT DISTINCT attendance_date
                    FROM attendance
                    ORDER BY attendance_date DESC
                    """,
                    conn
                )

        except sqlite3.Error as exc:
            st.error(f"Could not retrieve attendance dates: {exc}")
            st.stop()

        if attendance_dates.empty:
            st.warning(
                "No saved attendance records found. "
                "Please mark and save attendance first."
            )
            st.stop()

        available_dates = pd.to_datetime(
            attendance_dates["attendance_date"],
            errors="coerce"
        ).dropna().dt.date.tolist()

        if not available_dates:
            st.warning("No valid attendance dates found.")
            st.stop()

        date = st.selectbox(
            "Select Attendance Date",
            available_dates,
            format_func=lambda d: d.strftime("%d %B %Y")
        )

        # Retrieve actual present count from SQLite.
        residents = get_present_count(date)

        if residents is None:
            st.error(
                "Attendance has not been saved for this date."
            )
            st.stop()

        day = date.strftime("%A")

        st.metric(
            "Students Present (SQLite)",
            residents
        )

        st.caption(
            "Live count retrieved from saved lunch attendance. "
            "For breakfast and dinner, this lunch count is used "
            "as an estimate."
        )

        # ------------------------------------------
        # PREDICTION FORM
        # ------------------------------------------

        with st.form("prediction_form"):

            st.write(f"Day: **{day}**")

            menu = st.selectbox(
                "Menu Name",
                menus
            )

            c1, c2 = st.columns(2)

            with c1:

                exam = st.checkbox("Exam Day")

                vacation = st.checkbox("Vacation")

                temperature = st.number_input(
                    "Temperature (°C)",
                    min_value=-10.0,
                    max_value=55.0,
                    value=27.0
                )

            with c2:

                festival = st.checkbox("Festival")

                special_event = st.checkbox("Special Event")

                rain = st.slider(
                    "Rain Index",
                    0.0,
                    1.0,
                    0.1,
                    step=0.001
                )

            popularity = st.slider(
                "Menu Popularity Score",
                0.0,
                1.0,
                0.8,
                step=0.001
            )

            submitted = st.form_submit_button(
                "✦ Predict Food Requirement",
                use_container_width=True,
                type="primary"
            )

        # ------------------------------------------
        # RUN PREDICTION
        # ------------------------------------------

        if submitted:

            try:

                row = pd.DataFrame([{

                    "meal_category": meal,

                    "menu_name": menu,

                    "residents_present": residents,

                    "day_of_week": DAYS.index(day),

                    "weekend_flag": int(
                        day in ("Saturday", "Sunday")
                    ),

                    "exam_flag": int(exam),

                    "vacation_flag": int(vacation),

                    "festival_flag": int(festival),

                    "special_event_flag": int(special_event),

                    "temperature_c": temperature,

                    "rain_index": rain,

                    "menu_popularity_score": popularity

                }])

                prediction = max(
                    0.0,
                    float(model.predict(row[FEATURES])[0])
                )

                st.session_state["last_prediction"] = {

                    "prediction": prediction,
                    "meal": meal,
                    "menu": menu,
                    "date": str(date),
                    "day": day,
                    "residents": residents

                }

                st.success(
                    "Prediction generated successfully!"
                )

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")

    # ----------------------------------------------
    # RIGHT: PREDICTION RESULT
    # ----------------------------------------------

    with right:

        st.markdown(
            '<div class="section-label">Prediction Result</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.get("last_prediction")

        # Do not display outdated results.
        if result and (
            result["meal"] != meal
            or result["menu"] != menu
            or result["date"] != str(date)
            or result["residents"] != residents
        ):
            result = None

        image_path = IMAGE_DIR / MEAL_IMAGES[meal]

        if image_path.is_file():

            encoded = base64.b64encode(
                image_path.read_bytes()
            ).decode()

            img_html = (
                '<div class="result-img" '
                f'style="background-image:url(data:image/jpeg;base64,{encoded})">'
                '</div>'
            )

        else:

            img_html = ""

        if result:

            text_html = (
                '<div class="result-label">Predicted Quantity</div>'
                f'<div class="result-value">{result["prediction"]:.0f} kg</div>'
                f'<div class="result-sub">of food for '
                f'{html.escape(result["meal"].lower())} · '
                f'{html.escape(result["menu"])}</div>'
            )

        else:

            text_html = (
                '<div class="result-label">Predicted Quantity</div>'
                '<div class="result-value">— kg</div>'
                '<div class="result-empty">Fill in the form and press '
                '<b>Predict Food Requirement</b>.</div>'
            )

        st.markdown(
            f'<div class="result-card">'
            f'<div class="result-text">{text_html}</div>'
            f'{img_html}</div>',
            unsafe_allow_html=True
        )

        if not image_path.is_file():

            st.caption(
                f"Add {MEAL_IMAGES[meal]} to the images folder "
                f"to show the {meal.lower()} picture."
            )

        # ------------------------------------------
        # RESULT SUMMARY
        # ------------------------------------------

        if result:

            prediction = result["prediction"]

            st.markdown(
                '<div class="note-ok">✅ Based on the synthetic '
                'training data and our trained model, the estimated '
                f'food requirement for this meal is '
                f'<b>{prediction:.0f} kg</b>. '
                f'Illustrative 5% buffer: '
                f'<b>{prediction * 1.05:.0f} kg</b> '
                '(not validated with real data).</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-label">Input Summary</div>',
                unsafe_allow_html=True
            )

            rows = [
                ("Date", result["date"]),
                ("Day", result["day"]),
                ("Meal", result["meal"]),
                ("Menu", result["menu"]),
                ("Residents Present", result["residents"])
            ]

            body = "".join(
                f"<tr><td>{html.escape(str(k))}</td>"
                f"<td>{html.escape(str(v))}</td></tr>"
                for k, v in rows
            )

            st.markdown(
                f'<table class="summary">{body}</table>',
                unsafe_allow_html=True
            )

    # ----------------------------------------------
    # FOOD PREPARATION PLANNING
    # ----------------------------------------------

    current_result = st.session_state.get("last_prediction")

    if current_result and (
        current_result["meal"] == meal
        and current_result["menu"] == menu
        and current_result["date"] == str(date)
        and current_result["residents"] == residents
    ):

        prediction = current_result["prediction"]

        st.markdown(
            '<div class="section-label">'
            '🍽️ Food Preparation Planning</div>',
            unsafe_allow_html=True
        )

        planned = st.number_input(
            "Planned food preparation (kg)",
            min_value=0.0,
            value=200.0,
            step=1.0
        )

        surplus = max(
            0.0,
            planned - prediction
        )

        shortage = max(
            0.0,
            prediction - planned
        )

        a, b, c = st.columns(3)

        a.metric(
            "Planned Preparation",
            f"{planned:.2f} kg"
        )

        b.metric(
            "Potential Surplus",
            f"{surplus:.2f} kg"
        )

        c.metric(
            "Potential Shortage",
            f"{shortage:.2f} kg"
        )

        st.caption(
            "Potential surplus/shortage compares planned food "
            "with predicted demand; it is not measured food waste."
        )


# --------------------------------------------------
# PAGE 2: MENU ANALYSIS
# --------------------------------------------------

elif page == "Menu Analysis":

    st.title("Menu Analysis")

    st.caption(
        "Descriptive analysis of the synthetic dataset; "
        "not dish-level forecasts."
    )

    # 1. MEAL-WISE CONSUMPTION
    st.markdown("### 1. Average Food Consumption by Meal")

    meal_consumption = (
        df.groupby("meal_category")["food_consumed_kg"]
        .mean()
        .sort_values(ascending=False)
        .to_frame("Average Consumption (kg)")
    )

    st.bar_chart(
        meal_consumption,
        use_container_width=True
    )

    # 2. MENU-WISE CONSUMPTION
    st.markdown("### 2. Top 10 Menus by Average Consumption")

    menu_consumption = (
        df.groupby("menu_name")["food_consumed_kg"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
        .to_frame("Average Consumption (kg)")
    )

    st.bar_chart(
        menu_consumption,
        use_container_width=True
    )

    st.dataframe(
        menu_consumption.sort_values(
            "Average Consumption (kg)",
            ascending=False
        ).round(2),
        use_container_width=True
    )

    # 3. MEAL-WISE FOOD WASTAGE
    st.markdown("### 3. Average Food Wastage by Meal")

    meal_wastage = (
        df.groupby("meal_category")["food_wasted_kg"]
        .mean()
        .sort_values(ascending=False)
        .to_frame("Average Food Wasted (kg)")
    )

    st.bar_chart(
        meal_wastage,
        use_container_width=True
    )

    # 4. MENU-WISE FOOD WASTAGE
    st.markdown("### 4. Top 10 Menus by Average Food Wastage")

    menu_wastage = (
        df.groupby("menu_name")["food_wasted_kg"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
        .to_frame("Average Food Wasted (kg)")
    )

    st.bar_chart(
        menu_wastage,
        use_container_width=True
    )

    st.dataframe(
        menu_wastage.sort_values(
            "Average Food Wasted (kg)",
            ascending=False
        ).round(2),
        use_container_width=True
    )

    st.info(
        "These results describe historical averages from "
        "synthetic data. They do not represent actual hostel "
        "measurements or future menu predictions."
    )




# --------------------------------------------------
# PAGE 3: HISTORICAL DATA
# --------------------------------------------------

elif page == "Historical Data":

    st.title("Historical Data")

    st.caption(
        "Historical food consumption and wastage analysis "
        "using synthetic hostel records."
    )

    # PREPARE HISTORICAL DATA
    historical = df.copy()

    historical["date"] = pd.to_datetime(
        historical["date"],
        errors="coerce"
    )

    historical = historical.dropna(
        subset=["date"]
    )

    historical = historical.sort_values("date")

    # SUMMARY METRICS
    total_records = len(historical)
    total_consumed = historical["food_consumed_kg"].sum()
    total_wasted = historical["food_wasted_kg"].sum()
    average_waste = historical["waste_percentage"].mean()

    st.markdown("### Historical Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Food Consumed", f"{total_consumed:,.2f} kg")
    c3.metric("Food Wasted", f"{total_wasted:,.2f} kg")
    c4.metric("Average Waste", f"{average_waste:.2f}%")

    # DAILY FOOD CONSUMPTION AND WASTE
    st.markdown("### 1. Daily Food Consumption and Waste")

    daily_summary = (
        historical
        .groupby("date")[
            ["food_consumed_kg", "food_wasted_kg"]
        ]
        .sum()
        .sort_index()
    )

    st.line_chart(
        daily_summary,
        use_container_width=True
    )

    st.caption(
        "Daily total food consumed and food wasted across all meals."
    )

    # MEAL-WISE ANALYSIS
    st.markdown("### 2. Meal-wise Food Consumption")

    meal_summary = (
        historical
        .groupby("meal_category")[
            ["food_consumed_kg", "food_wasted_kg"]
        ]
        .sum()
        .sort_index()
    )

    st.bar_chart(
        meal_summary,
        use_container_width=True
    )

    st.caption(
        "Comparison of total food consumption and wastage "
        "across Breakfast, Lunch and Dinner."
    )

    # MONTHLY ANALYSIS
    st.markdown("### 3. Monthly Food Consumption Trend")

    historical["month_year"] = (
        historical["date"].dt.to_period("M").astype(str)
    )

    monthly_summary = (
        historical
        .groupby("month_year")[
            ["food_consumed_kg", "food_wasted_kg"]
        ]
        .sum()
        .sort_index()
    )

    st.bar_chart(
        monthly_summary,
        use_container_width=True
    )

    st.caption(
        "Monthly comparison of food consumed and food wasted."
    )

    # HISTORICAL RECORDS TABLE
    st.markdown("### Historical Records")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Comparison of machine learning models evaluated "
        "on the held-out synthetic test dataset."
    )

    metrics = pd.DataFrame({
        "Model": [
            "Baseline",
            "Random Forest (With Bookings)",
            "Gradient Boosting",
            "Random Forest (Attendance Only)",
            "Linear Regression",
            "Decision Tree"
        ],
        "MAE (kg)": [
            26.31,
            6.954,
            7.410,
            7.753,
            9.444,
            9.656
        ],
        "RMSE (kg)": [
            37.12,
            9.178,
            9.665,
            10.203,
            12.321,
            12.634
        ],
        "R2 Score": [
            None,
            0.9687,
            0.9653,
            0.9613,
            0.9435,
            0.9406
        ]
    })

    # MODEL COMPARISON TABLE
    st.markdown("### Model Comparison")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    # VISUAL MODEL COMPARISON
    st.markdown("### Visual Model Comparison")

    st.markdown("#### 1. Mean Absolute Error (MAE)")
    st.caption("Lower MAE indicates better prediction accuracy.")

    mae_chart = metrics.set_index("Model")[["MAE (kg)"]]

    st.bar_chart(mae_chart)

    st.markdown("#### 2. Root Mean Squared Error (RMSE)")
    st.caption("Lower RMSE indicates fewer large prediction errors.")

    rmse_chart = metrics.set_index("Model")[["RMSE (kg)"]]

    st.bar_chart(rmse_chart)

    st.markdown("#### 3. R² Score Comparison")
    st.caption("Higher R² indicates a better fit to the test data.")

    r2_chart = (
        metrics
        .dropna(subset=["R2 Score"])
        .set_index("Model")[["R2 Score"]]
    )

    st.bar_chart(r2_chart)

    # SELECTED MODEL
    st.markdown("### Selected Model")

    st.success(
        "Gradient Boosting was selected for the prototype. "
        "It does not depend on advance booking data and "
        "uses attendance and other available features."
    )

    st.warning(
        "All evaluation results are based on synthetic hostel "
        "data. Real-world prediction accuracy has not yet "
        "been established."
    )

    # HELD-OUT RECORD TESTING
    st.markdown("### Test a Held-out Record")

    test = df[
        pd.to_datetime(df["date"], errors="coerce")
        >= pd.Timestamp("2025-08-07")
    ].reset_index(drop=True)

    if not test.empty:

        record = st.number_input(
            "Test record index",
            min_value=0,
            max_value=len(test) - 1,
            value=0,
            step=1
        )

        if st.button("Test Model"):

            example = test.iloc[[int(record)]]

            actual = float(
                example["food_consumed_kg"].iloc[0]
            )

            predicted = float(
                model.predict(example[FEATURES])[0]
            )

            a, b, c = st.columns(3)

            a.metric(
                "Actual",
                f"{actual:.2f} kg"
            )

            b.metric(
                "Predicted",
                f"{predicted:.2f} kg"
            )

            c.metric(
                "Absolute Error",
                f"{abs(actual - predicted):.2f} kg"
            )

            st.markdown("### Input Features")

            st.dataframe(
                example[FEATURES],
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning(
            "No held-out test records were found."
        )



# --------------------------------------------------
# PAGE 5: STUDENT ATTENDANCE
# --------------------------------------------------

elif page == "Student Attendance":

    render_attendance_page()


# --------------------------------------------------
# PAGE 6: ABOUT
# --------------------------------------------------

elif page == "About":

    st.title("About CanteenAI")

    st.write(
        "A college mini-project prototype for estimating food "
        "demand and exploring potential surplus or shortages."
    )

    st.markdown(
        "**Objective 1:** Attendance data preprocessing and "
        "automated retrieval of daily attendance.  \n"
        "**Objective 2:** Data preprocessing and machine-learning "
        "prediction.  \n"
        "**Objective 3:** Demonstration of food preparation planning "
        "and potential surplus/shortage estimates."
    )

    st.warning(
        "The prediction model currently uses synthetic hostel "
        "records. The attendance integration uses the processed "
        "hostel register. Real canteen deployment requires "
        "additional real-world data and model validation."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CanteenAI · College Mini Project · Synthetic Data Prototype"
)
