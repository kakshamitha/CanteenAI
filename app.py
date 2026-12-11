
import base64
import html
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from attendance import (
    render_attendance_page,
    get_present_count,
    get_attendance_dates
)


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
SIM_PATH = BASE_DIR / "data" / "waste_simulation.csv"

IMAGE_DIR = BASE_DIR / "images"

MEAL_IMAGES = {
    "Breakfast": "breakfast.jpg",
    "Lunch": "lunch.jpg",
    "Dinner": "dinner.jpg"
}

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

GREEN = "#1f6b4e"
ORANGE = "#c0662f"

SELECTED_MODEL_R2 = 0.9653
SELECTED_MODEL_MAE = 7.41


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&family=Source+Serif+4:wght@600;700&display=swap');

    :root {
        --bg: #f7f7f3;
        --line: #e0e2d9;
        --ink: #1d2b24;
        --muted: #667168;
        --accent: #1f6b4e;
        --accent-dark: #165239;
        --accent-soft: #e6efe9;
        --terracotta: #c0662f;
    }

    .stApp {
        background: var(--bg);
        color: var(--ink);
    }

    .stApp, .stMarkdown, .stMarkdown p, label, input,
    .stButton button, .stCaption, [data-testid="stMetric"] {
        font-family: 'Source Sans 3', 'Segoe UI', sans-serif;
    }

    h1, h2, h3, h4 {
        font-family: 'Source Serif 4', Georgia, serif;
        color: var(--ink);
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    h1 {
        font-size: 2.1rem;
        padding-bottom: .1rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stAppDeployButton"],
    .stAppDeployButton,
    footer {
        display: none !important;
    }

    .block-container {
        padding-top: 2.6rem !important;
        max-width: 1400px;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }

    .brand-name {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--ink);
        line-height: 1.1;
    }

    .brand-name span {
        color: var(--accent);
    }

    .brand-sub {
        font-size: .85rem;
        color: var(--muted);
        margin-top: .15rem;
    }

    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        justify-content: flex-start;
        text-align: left;
        background: transparent;
        border: none;
        border-radius: 8px;
        color: #3a4a41;
        font-weight: 500;
        padding: .55rem .9rem;
        gap: .7rem;
    }

    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
        background: var(--accent-soft) !important;
        color: var(--accent-dark) !important;
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
        background: #f1f3ee;
        color: var(--accent-dark);
    }

    .muted {
        color: var(--muted);
        font-size: 1rem;
        margin-top: -.3rem;
        margin-bottom: 1rem;
    }

    .note {
        background: #f3efe1;
        border-radius: 8px;
        padding: .7rem 1rem;
        color: #5b5233;
        font-size: .92rem;
        margin-bottom: 1.2rem;
    }

    .card-title {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: var(--ink);
        margin-bottom: .5rem;
    }

    .panel-title {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--ink);
        margin: 1.4rem 0 .4rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 10px;
    }

    div[data-testid="stForm"] {
        border: none;
        padding: 0;
        background: transparent;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--line);
        padding: .8rem 1rem;
        border-radius: 10px;
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    div[data-testid="stMetricValue"] {
        color: var(--ink);
        font-weight: 700;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }

    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stDateInput"] input,
    div[data-testid="stTextInput"] input {
        background: #f5f6f1;
        border-radius: 8px;
    }

    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button {
        background: var(--accent);
        color: #fff;
        border-radius: 8px;
        border: 0;
        padding: .65rem 1rem;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: var(--accent-dark);
        color: #fff;
    }

    .stat-row {
        display: flex;
        gap: .8rem;
        margin: .7rem 0 1rem;
    }

    .stat {
        flex: 1;
        background: #f5f6f1;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: .65rem .9rem;
    }

    .stat-label {
        font-size: .8rem;
        color: var(--muted);
    }

    .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--ink);
        line-height: 1.25;
    }

    .result-card {
        display: flex;
        align-items: stretch;
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 10px;
        min-height: 14rem;
        overflow: hidden;
    }

    .result-text {
        flex: 1.15;
        padding: 1.4rem 1.5rem;
    }

    .result-img {
        flex: 1;
        background-size: cover;
        background-position: center;
        min-height: 14rem;
    }

    .result-label {
        color: var(--muted);
        font-size: .95rem;
        font-weight: 600;
    }

    .result-value {
        font-family: 'Source Serif 4', Georgia, serif;
        color: var(--accent-dark);
        font-size: 3.3rem;
        font-weight: 700;
        line-height: 1.15;
        margin: .25rem 0;
    }

    .result-sub {
        color: var(--muted);
        font-size: 1rem;
    }

    .result-empty {
        color: var(--muted);
    }

    .small-note {
        color: var(--muted);
        font-size: .85rem;
        margin-bottom: 1rem;
    }

    .summary {
        width: 100%;
        border-collapse: collapse;
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 1rem;
    }

    .summary td {
        padding: .55rem 1rem;
        border-bottom: 1px solid #eef0ea;
        font-size: .95rem;
    }

    .summary tr:last-child td {
        border-bottom: 0;
    }

    .summary td:first-child {
        width: 45%;
        color: var(--muted);
        background: #fafbf8;
        border-right: 1px solid #eef0ea;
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


def load_simulation():
    """Return the waste simulation table, or None if not generated."""

    if SIM_PATH.exists():
        return pd.read_csv(SIM_PATH)

    return None


def style_chart(chart):

    return (
        chart
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#e6e8e0",
            domainColor="#c9cdc2",
            tickColor="#c9cdc2",
            labelColor="#5b665f",
            titleColor="#5b665f"
        )
        .configure_legend(labelColor="#5b665f")
    )


def waste_strategy_chart(sim):

    long = sim.melt(
        id_vars="Strategy",
        value_vars=["Waste %", "Shortage rate %"],
        var_name="Metric",
        value_name="Percent"
    )

    try:

        chart = (
            alt.Chart(long)
            .mark_bar(
                cornerRadiusTopLeft=3,
                cornerRadiusTopRight=3
            )
            .encode(
                x=alt.X(
                    "Strategy:N",
                    sort=list(sim["Strategy"]),
                    axis=alt.Axis(
                        labelAngle=-15,
                        title=None,
                        labelLimit=200
                    )
                ),
                xOffset="Metric:N",
                y=alt.Y("Percent:Q", title="Percent (%)"),
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(
                        domain=["Waste %", "Shortage rate %"],
                        range=[GREEN, ORANGE]
                    ),
                    legend=alt.Legend(
                        orientation="top",
                        title=None
                    )
                ),
                tooltip=[
                    "Strategy",
                    "Metric",
                    alt.Tooltip("Percent:Q", format=".2f")
                ]
            )
            .properties(height=340)
        )

        st.altair_chart(
            style_chart(chart),
            width="stretch"
        )

    except Exception:

        st.bar_chart(
            sim.set_index("Strategy")[
                ["Waste %", "Shortage rate %"]
            ],
            color=[GREEN, ORANGE],
            width="stretch"
        )


def go_to(page_name):

    st.session_state.active_page = page_name
    st.rerun()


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
        '<div class="brand-name">Canteen<span>AI</span></div>'
        '<div class="brand-sub">Food demand prediction</div>',
        unsafe_allow_html=True
    )

    st.divider()

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"

    navigation = [
        ("Dashboard", ":material/dashboard:"),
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
            width="stretch"
        ):
            st.session_state.active_page = label
            st.rerun()

    page = st.session_state.active_page

    st.divider()

    st.caption("College mini-project · Synthetic dataset")


# --------------------------------------------------
# PAGE 0: DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("Overview")

    st.markdown(
        '<div class="muted">How much food the mess wastes today, '
        'and what the prediction model could change.</div>',
        unsafe_allow_html=True
    )

    sim = load_simulation()

    hist = df.copy()

    hist["date"] = pd.to_datetime(
        hist["date"],
        errors="coerce"
    )

    hist = hist.dropna(subset=["date"])

    avg_waste = hist["waste_percentage"].mean()

    # ----------------------------------------------
    # LATEST SAVED ATTENDANCE
    # ----------------------------------------------

    latest_attendance = None
    latest_date = None

    try:

        attendance_dates = get_attendance_dates()

        if not attendance_dates.empty:

            available_dates = pd.to_datetime(
                attendance_dates["attendance_date"],
                errors="coerce"
            ).dropna()

            if not available_dates.empty:

                latest_date = available_dates.max().date()

                latest_attendance = get_present_count(
                    latest_date
                )

    except Exception as exc:

        st.warning(
            f"Could not retrieve latest attendance: {exc}"
        )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Historical average waste",
        f"{avg_waste:.2f}%",
        help="Average share of prepared food that was wasted in the dataset."
    )

    model_row = None
    current_row = None

    if sim is not None:

        match_model = sim[
            sim["Strategy"] == "Model + 10% buffer"
        ]

        match_current = sim[
            sim["Strategy"] == "Current practice"
        ]

        if not match_model.empty and not match_current.empty:

            model_row = match_model.iloc[0]
            current_row = match_current.iloc[0]

    if model_row is not None:

        k2.metric(
            "Waste with model (+10% buffer)",
            f"{model_row['Waste %']:.2f}%",
            delta=f"{model_row['Waste %'] - current_row['Waste %']:+.2f} pts",
            delta_color="inverse",
            help="Simulated on the held-out test period."
        )

    else:

        k2.metric(
            "Waste with model (+10% buffer)",
            "—",
            help="Run waste_simulation.py to generate this value."
        )

    k3.metric(
        "Model error (MAE)",
        f"{SELECTED_MODEL_MAE:.2f} kg",
        help=f"Gradient Boosting. R² = {SELECTED_MODEL_R2}."
    )

    if latest_attendance is not None:

        k4.metric(
            "Latest attendance",
            f"{latest_attendance}",
            help=f"Students present on {latest_date.strftime('%d %B %Y')}."
        )

    else:

        k4.metric(
            "Latest attendance",
            "—"
        )

    # ----------------------------------------------
    # TREND AND MEAL CHARTS
    # ----------------------------------------------

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown(
            '<div class="panel-title">Monthly waste trend</div>',
            unsafe_allow_html=True
        )

        monthly = (
            hist
            .groupby(
                hist["date"].dt.to_period("M").dt.to_timestamp()
            )["waste_percentage"]
            .mean()
            .reset_index()
        )

        trend = (
            alt.Chart(monthly)
            .mark_line(
                color=GREEN,
                strokeWidth=2.5,
                point=alt.OverlayMarkDef(
                    size=35,
                    filled=True,
                    color=GREEN
                )
            )
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("waste_percentage:Q", title="Waste (%)"),
                tooltip=[
                    alt.Tooltip(
                        "date:T",
                        title="Month",
                        format="%b %Y"
                    ),
                    alt.Tooltip(
                        "waste_percentage:Q",
                        title="Waste %",
                        format=".2f"
                    )
                ]
            )
            .properties(height=300)
        )

        st.altair_chart(
            style_chart(trend),
            width="stretch"
        )

    with right:

        st.markdown(
            '<div class="panel-title">Average waste by meal</div>',
            unsafe_allow_html=True
        )

        by_meal = (
            hist
            .groupby("meal_category")["waste_percentage"]
            .mean()
            .reset_index()
        )

        meal_chart = (
            alt.Chart(by_meal)
            .mark_bar(
                color=GREEN,
                cornerRadiusTopLeft=3,
                cornerRadiusTopRight=3
            )
            .encode(
                x=alt.X(
                    "meal_category:N",
                    sort=["Breakfast", "Lunch", "Dinner"],
                    axis=alt.Axis(labelAngle=0),
                    title=None
                ),
                y=alt.Y(
                    "waste_percentage:Q",
                    title="Waste (%)"
                ),
                tooltip=[
                    alt.Tooltip(
                        "meal_category:N",
                        title="Meal"
                    ),
                    alt.Tooltip(
                        "waste_percentage:Q",
                        title="Waste %",
                        format=".2f"
                    )
                ]
            )
            .properties(height=300)
        )

        st.altair_chart(
            style_chart(meal_chart),
            width="stretch"
        )

    # ----------------------------------------------
    # WASTE REDUCTION RESULT
    # ----------------------------------------------

    st.markdown(
        '<div class="panel-title">Waste and shortage by strategy</div>',
        unsafe_allow_html=True
    )

    if sim is not None:

        waste_strategy_chart(sim)

        st.caption(
            "Simulated on the held-out synthetic test period. "
            "A larger buffer lowers shortage risk but increases waste. "
            "The 10% buffer is the recommended balance."
        )

    else:

        st.info(
            "Run waste_simulation.py to show this chart."
        )

    # ----------------------------------------------
    # QUICK ACTIONS
    # ----------------------------------------------

    st.markdown(
        '<div class="panel-title">Go to</div>',
        unsafe_allow_html=True
    )

    q1, q2, q3 = st.columns(3)

    if q1.button(
        "Mark today's attendance",
        icon=":material/assignment:",
        width="stretch"
    ):
        go_to("Student Attendance")

    if q2.button(
        "Predict food demand",
        icon=":material/home:",
        type="primary",
        width="stretch"
    ):
        go_to("Predict Demand")

    if q3.button(
        "View model performance",
        icon=":material/show_chart:",
        width="stretch"
    ):
        go_to("Model Performance")

    st.caption(
        "All figures come from synthetic hostel data and illustrate "
        "the method; they are not measurements from a real hostel."
    )


# --------------------------------------------------
# PAGE 1: PREDICT DEMAND
# --------------------------------------------------

elif page == "Predict Demand":

    st.title("Predict food demand")

    st.markdown(
        '<div class="muted">Estimate how much to cook for a meal, '
        'based on the saved attendance count.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="note">Prototype trained on synthetic hostel data. '
        'The register holds lunch attendance only, so breakfast and '
        'dinner use the same count as an estimate. Not yet validated '
        'on real hostel operations.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(
        [1, 1.1],
        gap="large"
    )

    # ----------------------------------------------
    # LEFT: INPUT DETAILS
    # ----------------------------------------------

    with left:

        with st.container(border=True):

            st.markdown(
                '<div class="card-title">Meal and attendance</div>',
                unsafe_allow_html=True
            )

            meal = st.selectbox(
                "Meal",
                ["Breakfast", "Lunch", "Dinner"]
            )

            menus = sorted(
                df.loc[
                    df["meal_category"] == meal,
                    "menu_name"
                ].dropna().unique().tolist()
            )

            if not menus:

                st.error(
                    f"No menu data available for {meal}."
                )

                st.stop()

            # --------------------------------------
            # FIXED: GET ATTENDANCE DATES
            # --------------------------------------

            try:

                attendance_dates = get_attendance_dates()

            except Exception as exc:

                st.error(
                    f"Could not retrieve attendance dates: {exc}"
                )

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

                st.warning(
                    "No valid attendance dates found."
                )

                st.stop()

            date = st.selectbox(
                "Attendance date",
                available_dates,
                format_func=lambda d: d.strftime("%d %B %Y")
            )

            # --------------------------------------
            # GET PRESENT COUNT
            # --------------------------------------

            try:

                residents = get_present_count(date)

            except Exception as exc:

                st.error(
                    f"Could not retrieve attendance count: {exc}"
                )

                st.stop()

            if residents is None:

                st.error(
                    "Attendance has not been saved for this date."
                )

                st.stop()

            min_train = int(
                df["residents_present"].quantile(0.05)
            )

            if residents < min_train:

                st.warning(
                    f"Attendance ({residents}) is far below the "
                    f"training range (typically {min_train}+). "
                    "The prediction may be unreliable."
                )

            day = date.strftime("%A")

            st.markdown(
                '<div class="stat-row">'
                '<div class="stat"><div class="stat-label">'
                'Students present (saved)</div>'
                f'<div class="stat-value">{residents}</div></div>'
                '<div class="stat"><div class="stat-label">Day</div>'
                f'<div class="stat-value">{day}</div></div>'
                '</div>',
                unsafe_allow_html=True
            )

            # --------------------------------------
            # PREDICTION FORM
            # --------------------------------------

            with st.form("prediction_form"):

                menu = st.selectbox(
                    "Menu",
                    menus
                )

                c1, c2 = st.columns(2)

                with c1:

                    exam = st.checkbox("Exam day")

                    vacation = st.checkbox("Vacation")

                    temperature = st.number_input(
                        "Temperature (°C)",
                        min_value=-10.0,
                        max_value=55.0,
                        value=27.0
                    )

                with c2:

                    festival = st.checkbox("Festival")

                    special_event = st.checkbox("Special event")

                    rain = st.slider(
                        "Rain index",
                        0.0,
                        1.0,
                        0.1,
                        step=0.001
                    )

                popularity = st.slider(
                    "Menu popularity score",
                    0.0,
                    1.0,
                    0.8,
                    step=0.001
                )

                submitted = st.form_submit_button(
                    "Predict food requirement",
                    width="stretch",
                    type="primary"
                )

            # --------------------------------------
            # RUN PREDICTION
            # --------------------------------------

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
                        float(
                            model.predict(row[FEATURES])[0]
                        )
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
                        "Prediction generated."
                    )

                except Exception as exc:

                    st.error(
                        f"Prediction failed: {exc}"
                    )

    # ----------------------------------------------
    # RIGHT: PREDICTION RESULT
    # ----------------------------------------------

    with right:

        result = st.session_state.get(
            "last_prediction"
        )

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
                '<div class="result-label">Predicted quantity</div>'
                f'<div class="result-value">{result["prediction"]:.0f} kg</div>'
                f'<div class="result-sub">for '
                f'{html.escape(result["meal"].lower())}'
                f' · {html.escape(result["menu"])}</div>'
            )

        else:

            text_html = (
                '<div class="result-label">Predicted quantity</div>'
                '<div class="result-value">— kg</div>'
                '<div class="result-empty">Fill in the form and press '
                '<b>Predict food requirement</b>.</div>'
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
                '<div class="stat-row">'
                '<div class="stat"><div class="stat-label">'
                'Predicted demand</div>'
                f'<div class="stat-value">{prediction:.0f} kg</div></div>'
                '<div class="stat"><div class="stat-label">'
                'Suggested to cook (+10%)</div>'
                f'<div class="stat-value">{prediction * 1.10:.0f} kg</div>'
                '</div></div>'
                '<div class="small-note">The 10% buffer comes from the '
                'waste simulation on synthetic test data. It is not '
                'validated with real data.</div>',
                unsafe_allow_html=True
            )

            rows = [
                ("Date", result["date"]),
                ("Day", result["day"]),
                ("Meal", result["meal"]),
                ("Menu", result["menu"]),
                ("Residents present", result["residents"])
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

    current_result = st.session_state.get(
        "last_prediction"
    )

    if current_result and (
        current_result["meal"] == meal
        and current_result["menu"] == menu
        and current_result["date"] == str(date)
        and current_result["residents"] == residents
    ):

        prediction = current_result["prediction"]

        with st.container(border=True):

            st.markdown(
                '<div class="card-title">Preparation check</div>',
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
                "Planned preparation",
                f"{planned:.2f} kg"
            )

            b.metric(
                "Potential surplus",
                f"{surplus:.2f} kg"
            )

            c.metric(
                "Potential shortage",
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

    st.markdown(
        "### 1. Average Food Consumption by Meal"
    )

    meal_consumption = (
        df.groupby("meal_category")["food_consumed_kg"]
        .mean()
        .sort_values(ascending=False)
        .to_frame("Average Consumption (kg)")
    )

    st.bar_chart(
        meal_consumption,
        color=GREEN,
        width="stretch"
    )

    st.markdown(
        "### 2. Top 10 Menus by Average Consumption"
    )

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
        color=GREEN,
        width="stretch"
    )

    st.dataframe(
        menu_consumption.sort_values(
            "Average Consumption (kg)",
            ascending=False
        ).round(2),
        width="stretch"
    )

    st.markdown(
        "### 3. Average Food Wastage by Meal"
    )

    meal_wastage = (
        df.groupby("meal_category")["food_wasted_kg"]
        .mean()
        .sort_values(ascending=False)
        .to_frame("Average Food Wasted (kg)")
    )

    st.bar_chart(
        meal_wastage,
        color=ORANGE,
        width="stretch"
    )

    st.markdown(
        "### 4. Top 10 Menus by Average Food Wastage"
    )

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
        color=ORANGE,
        width="stretch"
    )

    st.dataframe(
        menu_wastage.sort_values(
            "Average Food Wasted (kg)",
            ascending=False
        ).round(2),
        width="stretch"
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

    historical = df.copy()

    historical["date"] = pd.to_datetime(
        historical["date"],
        errors="coerce"
    )

    historical = historical.dropna(
        subset=["date"]
    )

    historical = historical.sort_values("date")

    total_records = len(historical)

    total_consumed = historical[
        "food_consumed_kg"
    ].sum()

    total_wasted = historical[
        "food_wasted_kg"
    ].sum()

    average_waste = historical[
        "waste_percentage"
    ].mean()

    st.markdown("### Historical Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Food Consumed", f"{total_consumed:,.2f} kg")
    c3.metric("Food Wasted", f"{total_wasted:,.2f} kg")
    c4.metric("Average Waste", f"{average_waste:.2f}%")

    st.markdown(
        "### 1. Daily Food Consumption and Waste"
    )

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
        color=[GREEN, ORANGE],
        width="stretch"
    )

    st.caption(
        "Daily total food consumed (green) and food wasted (orange) "
        "across all meals."
    )

    st.markdown(
        "### 2. Meal-wise Food Consumption"
    )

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
        color=[GREEN, ORANGE],
        width="stretch"
    )

    st.caption(
        "Comparison of total food consumption and wastage "
        "across Breakfast, Lunch and Dinner."
    )

    st.markdown(
        "### 3. Monthly Food Consumption Trend"
    )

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
        color=[GREEN, ORANGE],
        width="stretch"
    )

    st.caption(
        "Monthly comparison of food consumed and food wasted."
    )

    st.markdown("### Historical Records")

    st.dataframe(
        df,
        width="stretch",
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

    st.markdown("### Model Comparison")

    metrics_display = metrics.copy()

    metrics_display["R2 Score"] = (
        metrics_display["R2 Score"].map(
            lambda v: "N/A" if pd.isna(v) else f"{v:.4f}"
        )
    )

    st.dataframe(
        metrics_display,
        width="stretch",
        hide_index=True
    )

    st.markdown("### Visual Model Comparison")

    st.markdown("#### 1. Mean Absolute Error (MAE)")

    st.caption(
        "Lower MAE indicates better prediction accuracy."
    )

    mae_chart = metrics.set_index("Model")[["MAE (kg)"]]

    st.bar_chart(
        mae_chart,
        color=GREEN
    )

    st.markdown("#### 2. Root Mean Squared Error (RMSE)")

    st.caption(
        "Lower RMSE indicates fewer large prediction errors."
    )

    rmse_chart = metrics.set_index("Model")[["RMSE (kg)"]]

    st.bar_chart(
        rmse_chart,
        color=GREEN
    )

    st.markdown("#### 3. R² Score Comparison")

    st.caption(
        "Higher R² indicates a better fit to the test data."
    )

    r2_chart = (
        metrics
        .dropna(subset=["R2 Score"])
        .set_index("Model")[["R2 Score"]]
    )

    st.bar_chart(
        r2_chart,
        color=GREEN
    )

    st.markdown("### Selected Model")

    st.success(
        "Gradient Boosting was selected for the prototype. "
        "Random Forest (With Bookings) scored slightly better, but it "
        "needs advance booking data, which is not available in daily "
        "operation. Gradient Boosting uses attendance and other "
        "available features only."
    )

    st.warning(
        "All evaluation results are based on synthetic hostel "
        "data. Real-world prediction accuracy has not yet "
        "been established."
    )

    # ----------------------------------------------
    # WASTE REDUCTION SIMULATION
    # ----------------------------------------------

    st.markdown("### Waste Reduction Simulation")

    sim_table = load_simulation()

    if sim_table is not None:

        st.dataframe(
            sim_table,
            width="stretch",
            hide_index=True
        )

        waste_strategy_chart(sim_table)

        st.caption(
            "Simulated on the held-out synthetic test period. "
            "Current practice = food actually prepared; model rows = "
            "model prediction plus a safety buffer. Real-world "
            "savings need validation."
        )

    else:

        st.info(
            "Run waste_simulation.py to generate this table."
        )

    # ----------------------------------------------
    # HELD-OUT RECORD TESTING
    # ----------------------------------------------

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
                width="stretch",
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
