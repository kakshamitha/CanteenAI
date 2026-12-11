import sqlite3
from contextlib import closing
from datetime import date as date_type
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "data" / "canteen_attendance.db"


# --------------------------------------------------
# DATABASE HELPERS
# --------------------------------------------------

def get_connection():
    """Open a connection to the attendance database."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    return sqlite3.connect(DB_PATH)


def init_db():
    """
    Create the tables if they do not exist yet.

    The structure matches the existing database:
        students(id)
        attendance(attendance_date, student_id, present)
    """

    with closing(get_connection()) as conn:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_date TEXT NOT NULL,
                student_id INTEGER NOT NULL,
                present INTEGER NOT NULL,
                PRIMARY KEY (attendance_date, student_id),
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
            """
        )

        conn.commit()


def _to_iso(value):
    """Convert a date, datetime or string into YYYY-MM-DD."""

    return pd.to_datetime(value).date().isoformat()


# --------------------------------------------------
# STUDENT FUNCTIONS
# --------------------------------------------------

def get_students():
    """Return all students as a DataFrame with a student_id column."""

    init_db()

    with closing(get_connection()) as conn:

        return pd.read_sql_query(
            "SELECT id AS student_id FROM students ORDER BY id",
            conn
        )


def add_students(count):
    """Add a number of new students (ids are generated automatically)."""

    init_db()

    with closing(get_connection()) as conn:

        for _ in range(int(count)):
            conn.execute("INSERT INTO students DEFAULT VALUES")

        conn.commit()


def delete_student(student_id):
    """Remove a student and their attendance records."""

    init_db()

    with closing(get_connection()) as conn:

        conn.execute(
            "DELETE FROM attendance WHERE student_id = ?",
            (int(student_id),)
        )

        conn.execute(
            "DELETE FROM students WHERE id = ?",
            (int(student_id),)
        )

        conn.commit()


# --------------------------------------------------
# ATTENDANCE FUNCTIONS
# --------------------------------------------------

def get_attendance_dates():
    """Return a DataFrame with one column, attendance_date."""

    init_db()

    with closing(get_connection()) as conn:

        dates = pd.read_sql_query(
            "SELECT DISTINCT attendance_date "
            "FROM attendance ORDER BY attendance_date",
            conn
        )

    return dates


def get_present_count(attendance_date):
    """Return the number of students marked present on a date."""

    init_db()

    iso_date = _to_iso(attendance_date)

    with closing(get_connection()) as conn:

        cursor = conn.execute(
            "SELECT COUNT(*) FROM attendance "
            "WHERE attendance_date = ? AND present = 1",
            (iso_date,)
        )

        count = cursor.fetchone()[0]

    return int(count)


def load_attendance(attendance_date):
    """Return saved attendance for a date (student_id, present)."""

    init_db()

    iso_date = _to_iso(attendance_date)

    with closing(get_connection()) as conn:

        return pd.read_sql_query(
            "SELECT student_id, present FROM attendance "
            "WHERE attendance_date = ?",
            conn,
            params=(iso_date,)
        )


def save_attendance(attendance_date, marked_df):
    """
    Save attendance for a date.

    marked_df must have the columns: student_id, Present (bool).
    """

    init_db()

    iso_date = _to_iso(attendance_date)

    rows = [
        (
            iso_date,
            int(r["student_id"]),
            1 if bool(r["Present"]) else 0
        )
        for _, r in marked_df.iterrows()
    ]

    with closing(get_connection()) as conn:

        conn.execute(
            "DELETE FROM attendance WHERE attendance_date = ?",
            (iso_date,)
        )

        conn.executemany(
            "INSERT INTO attendance "
            "(attendance_date, student_id, present) VALUES (?, ?, ?)",
            rows
        )

        conn.commit()


def get_attendance_summary():
    """Return present, absent and total counts for every saved date."""

    init_db()

    with closing(get_connection()) as conn:

        return pd.read_sql_query(
            """
            SELECT
                attendance_date AS "Date",
                SUM(CASE WHEN present = 1 THEN 1 ELSE 0 END)
                    AS "Present",
                SUM(CASE WHEN present = 0 THEN 1 ELSE 0 END)
                    AS "Absent",
                COUNT(*) AS "Total"
            FROM attendance
            GROUP BY attendance_date
            ORDER BY attendance_date DESC
            """,
            conn
        )


# --------------------------------------------------
# STREAMLIT PAGE
# --------------------------------------------------

def render_attendance_page():
    """Render the Student Attendance page."""

    init_db()

    st.title("Student Attendance")

    st.markdown(
        '<div class="muted">Mark daily attendance. The saved present '
        'count is used on the Predict Demand page.</div>',
        unsafe_allow_html=True
    )

    mark_tab, students_tab, records_tab = st.tabs(
        ["Mark attendance", "Students", "Saved records"]
    )

    # ----------------------------------------------
    # TAB 1: MARK ATTENDANCE
    # ----------------------------------------------

    with mark_tab:

        students = get_students()

        if students.empty:

            st.info(
                "No students yet. Add students in the "
                "Students tab first."
            )

        else:

            selected_date = st.date_input(
                "Attendance date",
                value=date_type.today(),
                key="attendance_date_input"
            )

            saved = load_attendance(selected_date)

            table = students.merge(
                saved,
                on="student_id",
                how="left"
            )

            # Default to present when nothing has been saved yet
            table["Present"] = table["present"].fillna(1).astype(int) == 1

            table = table.rename(
                columns={"student_id": "Student ID"}
            )[["Student ID", "Present"]]

            if not saved.empty:

                st.caption(
                    "Attendance already saved for this date. "
                    "Saving again will overwrite it."
                )

            edited = st.data_editor(
                table,
                hide_index=True,
                width="stretch",
                disabled=["Student ID"],
                column_config={
                    "Present": st.column_config.CheckboxColumn(
                        "Present"
                    )
                },
                key=f"attendance_editor_{selected_date}"
            )

            present = int(edited["Present"].sum())
            total = len(edited)

            m1, m2, m3 = st.columns(3)

            m1.metric("Present", present)
            m2.metric("Absent", total - present)
            m3.metric("Total", total)

            if st.button(
                "Save attendance",
                type="primary",
                key="save_attendance_button"
            ):

                to_save = edited.rename(
                    columns={"Student ID": "student_id"}
                )[["student_id", "Present"]]

                save_attendance(selected_date, to_save)

                st.success(
                    f"Attendance saved for "
                    f"{selected_date.strftime('%d %B %Y')}: "
                    f"{present} present."
                )

    # ----------------------------------------------
    # TAB 2: STUDENTS
    # ----------------------------------------------

    with students_tab:

        current = get_students()

        st.metric("Total students", len(current))

        st.markdown("#### Add students")

        with st.form("add_students_form"):

            how_many = st.number_input(
                "Number of students to add",
                min_value=1,
                max_value=1000,
                value=1,
                step=1
            )

            add_clicked = st.form_submit_button(
                "Add students",
                type="primary"
            )

        if add_clicked:

            add_students(how_many)

            st.success(f"Added {int(how_many)} student(s).")

            st.rerun()

        if not current.empty:

            st.markdown("#### Student list")

            st.dataframe(
                current,
                width="stretch",
                hide_index=True
            )

            to_delete = st.selectbox(
                "Remove a student",
                current["student_id"].tolist(),
                key="delete_student_select"
            )

            if st.button("Remove student", key="delete_student_button"):

                delete_student(to_delete)

                st.success("Student removed.")

                st.rerun()

    # ----------------------------------------------
    # TAB 3: SAVED RECORDS
    # ----------------------------------------------

    with records_tab:

        summary = get_attendance_summary()

        if summary.empty:

            st.info("No attendance has been saved yet.")

        else:

            st.dataframe(
                summary,
                width="stretch",
                hide_index=True
            )

            view_date = st.selectbox(
                "View a date",
                summary["Date"].tolist(),
                key="records_view_date"
            )

            with closing(get_connection()) as conn:

                detail = pd.read_sql_query(
                    """
                    SELECT
                        student_id AS "Student ID",
                        CASE WHEN present = 1
                            THEN 'Present' ELSE 'Absent'
                        END AS "Status"
                    FROM attendance
                    WHERE attendance_date = ?
                    ORDER BY student_id
                    """,
                    conn,
                    params=(view_date,)
                )

            st.dataframe(
                detail,
                width="stretch",
                hide_index=True
            )