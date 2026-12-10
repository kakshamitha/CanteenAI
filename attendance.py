
import sqlite3
from pathlib import Path
from datetime import date

import pandas as pd
import streamlit as st


# Database location
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "canteen_attendance.db"


def get_connection():
    return sqlite3.connect(DB_PATH)
def get_present_count(selected_date):

    date_string = selected_date.isoformat()

    with get_connection() as conn:

        result = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE attendance_date = ?
            AND present = 1
            """,
            (date_string,)
        ).fetchone()

        total_records = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE attendance_date = ?
            """,
            (date_string,)
        ).fetchone()[0]

    if total_records == 0:
        return None

    return int(result[0])


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_date TEXT NOT NULL,
                student_id INTEGER NOT NULL,
                present INTEGER NOT NULL,
                PRIMARY KEY (attendance_date, student_id),
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """)


def render_attendance_page():

    initialize_database()

    st.title("Student Attendance")
    st.write(
        "Register anonymous student IDs and mark students "
        "present or absent for lunch."
    )

    # --------------------------------
    # REGISTER STUDENTS
    # --------------------------------

    st.subheader("Register Students")

    with st.form("register_students"):
        number = st.number_input(
            "Number of students to register",
            min_value=1,
            max_value=500,
            value=1,
            step=1
        )

        register = st.form_submit_button("Register Students")

    if register:
     with get_connection() as conn:
        current_count = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()[0]

        remaining = 500 - current_count

        if remaining <= 0:
            st.warning("Maximum of 500 students already registered.")

        elif int(number) > remaining:
            st.error(
                f"Only {remaining} more students can be registered."
            )

        else:
            conn.executemany(
                "INSERT INTO students DEFAULT VALUES",
                [()] * int(number)
            )

            st.success(f"{number} student ID(s) registered!")
            st.rerun()

    # --------------------------------
    # LOAD REGISTERED STUDENTS
    # --------------------------------

    with get_connection() as conn:
        students = pd.read_sql_query(
            "SELECT id FROM students ORDER BY id",
            conn
        )

    if students.empty:
        st.info("No students registered yet. Register students above.")
        return

    students["Student ID"] = students["id"].apply(
        lambda x: f"S{x:03d}"
    )

    st.metric("Total Registered Students", len(students))

    # --------------------------------
    # SELECT ATTENDANCE DATE
    # --------------------------------

    st.divider()
    st.subheader("Mark Lunch Attendance")

    selected_date = st.date_input(
        "Select Date",
        value=date.today()
    )

    date_string = selected_date.isoformat()

    # --------------------------------
    # LOAD EXISTING ATTENDANCE
    # --------------------------------

    with get_connection() as conn:
        existing = pd.read_sql_query(
            """
            SELECT student_id, present
            FROM attendance
            WHERE attendance_date = ?
            """,
            conn,
            params=(date_string,)
        )

    attendance_map = dict(
        zip(existing["student_id"], existing["present"])
    )

    attendance_df = pd.DataFrame({
        "Student ID": students["Student ID"],
        "Present": [
            bool(attendance_map.get(student_id, 0))
            for student_id in students["id"]
        ]
    })

    st.write("Tick the checkbox for every student present for lunch.")

    edited_df = st.data_editor(
        attendance_df,
        hide_index=True,
        use_container_width=True,
        disabled=["Student ID"],
        num_rows="fixed",
        key=f"attendance_{date_string}"
    )

    # --------------------------------
    # SAVE ATTENDANCE
    # --------------------------------

    if st.button("Save Lunch Attendance", type="primary"):

        with get_connection() as conn:
            for index, row in edited_df.iterrows():
                student_id = int(students.iloc[index]["id"])
                present = int(bool(row["Present"]))

                conn.execute(
                    """
                    INSERT INTO attendance
                    (attendance_date, student_id, present)
                    VALUES (?, ?, ?)
                    ON CONFLICT(attendance_date, student_id)
                    DO UPDATE SET present = excluded.present
                    """,
                    (date_string, student_id, present)
                )

        st.success("Lunch attendance saved successfully!")
        st.rerun()

    # --------------------------------
    # ATTENDANCE SUMMARY
    # --------------------------------

    st.divider()
# --------------------------------
# ATTENDANCE SUMMARY
# --------------------------------

    # --------------------------------
    # ATTENDANCE SUMMARY
    # --------------------------------

    st.divider()

    present_count = int(edited_df["Present"].sum())
    absent_count = len(students) - present_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Present", present_count)
    col2.metric("Absent", absent_count)
    col3.metric("Total", len(students))