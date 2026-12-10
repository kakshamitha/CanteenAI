# CanteenAI - Food Waste Prediction System

## About
A Streamlit prototype that estimates hostel food demand using machine learning and student attendance data.

## Objectives
1. Attendance data preprocessing and automated retrieval.
2. Machine-learning-based food demand prediction.
3. Demonstration of food preparation planning and potential surplus or shortage estimates.

## Technologies
- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib
- SQLite

## Main Files
- app.py: Main dashboard
- attendance.py: Attendance management
- process_attendance.py: Attendance preprocessing
- train_model.py: Model training and evaluation
- data/: Datasets and attendance database
- models/: Trained models and comparison results
- images/: Meal images
- notebook/: Experimentation notebooks

## Setup
Install dependencies: `pip install -r requirements.txt`
Run the application: `python -m streamlit run app.py`
Open the local URL displayed in the terminal.

## Limitations
- The prediction model uses synthetic hostel data.
- Attendance records are lunch-based; using the count for other meals is an approximation.
- Synthetic-data performance does not establish real-world accuracy.
- Real deployment requires actual meal-wise attendance, consumption, preparation, and waste data.

## Project Status
Academic prototype for demonstrating attendance integration, demand prediction, and food preparation planning.
