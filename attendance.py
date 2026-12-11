
import random
import re
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st


# ==================================================
# CONFIGURATION
# ==================================================

MAX_STUDENTS = 500

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "canteen_attendance.db"


# ==================================================
# DATABASE CONNECTION
# ==================================================

@contextmanager
def database():
    """Open, commit/rollback and safely close SQLite connection."""

    conn = sqlite3.connect(
        str(DB_PATH),
        timeout=30,
        check_same_thread=False
    )

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# ==================================================
# INITIALIZE DATABASE
# ==================================================

def initialize_database():
    """Create database tables and ensure student IDs exist."""

    with database() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_date TEXT NOT NULL,
                student_id INTEGER NOT NULL,
                present INTEGER NOT NULL
                    CHECK (present IN (0, 1)),
                PRIMARY KEY (attendance_date, student_id),
                FOREIGN KEY (student_id)
                    REFERENCES students(id)
            )
        """)

        current_count = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()[0]

        remaining = MAX_STUDENTS - current_count

        if remaining > 0:
            conn.executemany(
                "INSERT INTO students DEFAULT VALUES",
                [()] * remaining
            )


# ==================================================
# GET SAVED ATTENDANCE DATES
# ==================================================

def get_attendance_dates():
    """Return all dates for which attendance has been saved."""

    initialize_database()

    with database() as conn:

        attendance_dates = pd.read_sql_query(
            """
            SELECT DISTINCT attendance_date
            FROM attendance
            ORDER BY attendance_date DESC
            """,
            conn
        )

    return attendance_dates


# ==================================================
# STUDENT FUNCTIONS
# ==================================================

def get_students():

    initialize_database()

    with database() as conn:

        rows = conn.execute(
            "SELECT id FROM students ORDER BY id"
        ).fetchall()

    return [row[0] for row in rows]


def get_total_students():

    initialize_database()

    with database() as conn:

        result = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()

    return result[0]


def register_students(number):

    initialize_database()

    with database() as conn:

        current_count = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()[0]

        remaining = MAX_STUDENTS - current_count

        number = min(int(number), remaining)

        if number > 0:

            conn.executemany(
                "INSERT INTO students DEFAULT VALUES",
                [()] * number
            )

    return number


def parse_student_id(value):
    """Accept S001, s001 or 1."""

    if value is None:
        return None

    match = re.fullmatch(
        r"S?(\d+)",
        str(value).strip(),
        flags=re.IGNORECASE
    )

    if not match:
        return None

    student_id = int(match.group(1))

    if 1 <= student_id <= MAX_STUDENTS:
        return student_id

    return None


def get_student_label(student_id):

    return f"S{int(student_id):03d}"


# ==================================================
# ATTENDANCE FUNCTIONS
# ==================================================

def get_attendance(selected_date):

    initialize_database()

    if isinstance(selected_date, date):
        selected_date = selected_date.isoformat()

    with database() as conn:

        rows = conn.execute(
            """
            SELECT student_id, present
            FROM attendance
            WHERE attendance_date = ?
            ORDER BY student_id
            """,
            (str(selected_date),)
        ).fetchall()

    return {
        student_id: bool(present)
        for student_id, present in rows
    }


def get_present_count(selected_date):

    initialize_database()

    if isinstance(selected_date, date):
        selected_date = selected_date.isoformat()

    with database() as conn:

        result = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE attendance_date = ?
            AND present = 1
            """,
            (str(selected_date),)
        ).fetchone()

    return result[0]


def set_status(student_id, selected_date, present):
    """Save one student's attendance."""

    initialize_database()

    student_id = parse_student_id(student_id)

    if student_id is None:
        return

    if isinstance(selected_date, date):
        selected_date = selected_date.isoformat()

    with database() as conn:

        registered = conn.execute(
            "SELECT 1 FROM students WHERE id = ?",
            (student_id,)
        ).fetchone()

        if registered is None:
            return

        conn.execute(
            """
            INSERT INTO attendance (
                attendance_date,
                student_id,
                present
            )
            VALUES (?, ?, ?)

            ON CONFLICT(attendance_date, student_id)
            DO UPDATE SET present = excluded.present
            """,
            (
                str(selected_date),
                student_id,
                int(bool(present))
            )
        )


def set_all_status(selected_date, present):
    """Mark all registered students Present or Absent."""

    initialize_database()

    if isinstance(selected_date, date):
        selected_date = selected_date.isoformat()

    students = get_students()

    with database() as conn:

        conn.executemany(
            """
            INSERT INTO attendance (
                attendance_date,
                student_id,
                present
            )
            VALUES (?, ?, ?)

            ON CONFLICT(attendance_date, student_id)
            DO UPDATE SET present = excluded.present
            """,
            [
                (
                    str(selected_date),
                    student_id,
                    int(bool(present))
                )
                for student_id in students
            ]
        )


def mark_students_present(student_ids, selected_date):

    for student_id in student_ids:

        parsed_id = parse_student_id(student_id)

        if parsed_id is not None:
            set_status(
                parsed_id,
                selected_date,
                True
            )


def ensure_rows(selected_date):
    """Create absent records for students not yet marked."""

    initialize_database()

    if isinstance(selected_date, date):
        selected_date = selected_date.isoformat()

    students = get_students()

    with database() as conn:

        conn.executemany(
            """
            INSERT OR IGNORE INTO attendance (
                attendance_date,
                student_id,
                present
            )
            VALUES (?, ?, 0)
            """,
            [
                (str(selected_date), student_id)
                for student_id in students
            ]
        )


# ==================================================
# ATTENDANCE PAGE
# ==================================================

def render_attendance_page():

    initialize_database()

    st.title("Student Attendance")

    st.write(
        "Register anonymous student IDs and capture lunch "
        "attendance by ID check-in, file upload or by tapping "
        "Present / Absent."
    )

    # ----------------------------------------------
    # REGISTER STUDENTS
    # ----------------------------------------------

    st.subheader("Register Students")

    total_students = get_total_students()

    remaining = MAX_STUDENTS - total_students

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Registered Students",
            total_students
        )

    with col2:
        st.metric(
            "Available Registration Slots",
            remaining
        )

    if remaining > 0:

        number_to_register = st.number_input(
            "Number of students to register",
            min_value=1,
            max_value=remaining,
            value=1,
            step=1,
            key="register_number"
        )

        if st.button(
            "Register Students",
            key="register_button"
        ):

            added = register_students(number_to_register)

            st.success(
                f"Successfully registered {added} students."
            )

            st.rerun()

    else:

        st.info(
            "All 500 anonymous student IDs have been registered."
        )

    st.divider()

    # ----------------------------------------------
    # SELECT DATE
    # ----------------------------------------------

    st.subheader("Mark Lunch Attendance")

    selected_date = st.date_input(
        "Select Date",
        value=date.today(),
        key="attendance_date"
    )

    selected_date_string = selected_date.isoformat()

    students = get_students()

    attendance = get_attendance(selected_date_string)

    # ----------------------------------------------
    # ATTENDANCE SUMMARY
    # ----------------------------------------------

    present_count = sum(
        1 for value in attendance.values()
        if value
    )

    absent_count = sum(
        1 for value in attendance.values()
        if not value
    )

    not_marked = len(students) - len(attendance)

    summary1, summary2, summary3, summary4 = st.columns(4)

    summary1.metric("Present", present_count)
    summary2.metric("Absent", absent_count)
    summary3.metric("Not Marked", not_marked)
    summary4.metric("Total", len(students))

    st.divider()

    # ----------------------------------------------
    # OPTION 1: ID CHECK-IN
    # ----------------------------------------------

    st.subheader("Option 1: ID check-in (type or scan)")

    st.caption(
        "Enter or scan a student ID and press Mark Present."
    )

    with st.form("id_checkin_form"):

        entered_id = st.text_input(
            "Enter Student ID",
            placeholder="Example: S001"
        )

        checkin_submit = st.form_submit_button(
            "Mark Present"
        )

    if checkin_submit:

        student_id = parse_student_id(entered_id)

        if student_id is None or student_id not in students:

            st.error(
                "Invalid student ID. Use an ID between S001 and S500."
            )

        else:

            set_status(
                student_id,
                selected_date_string,
                True
            )

            st.success(
                f"{get_student_label(student_id)} marked Present."
            )

            st.rerun()

    st.divider()

    # ----------------------------------------------
    # OPTION 2: CSV UPLOAD
    # ----------------------------------------------

    st.subheader("Option 2: Upload attendance CSV")

    st.caption(
        "Upload a CSV containing a student_id column. "
        "You can optionally include a present or status column."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        key="attendance_csv"
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            uploaded_df.columns = [
                str(column).strip().lower()
                for column in uploaded_df.columns
            ]

            if "student_id" not in uploaded_df.columns:

                st.error(
                    "Your CSV must contain a student_id column."
                )

            else:

                st.dataframe(
                    uploaded_df.head(10),
                    width="stretch"
                )

                if st.button(
                    "Import Attendance",
                    key="import_attendance"
                ):

                    imported = 0
                    invalid = 0

                    for _, row in uploaded_df.iterrows():

                        student_id = parse_student_id(
                            row["student_id"]
                        )

                        if (
                            student_id is None
                            or student_id not in students
                        ):
                            invalid += 1
                            continue

                        if "present" in uploaded_df.columns:

                            value = str(
                                row["present"]
                            ).strip().lower()

                            is_present = value in [
                                "1", "true", "yes",
                                "present", "p"
                            ]

                        elif "status" in uploaded_df.columns:

                            value = str(
                                row["status"]
                            ).strip().lower()

                            is_present = value in [
                                "present", "p", "yes",
                                "true", "1"
                            ]

                        else:

                            is_present = True

                        set_status(
                            student_id,
                            selected_date_string,
                            is_present
                        )

                        imported += 1

                    st.success(
                        f"Imported {imported} attendance records."
                    )

                    if invalid:

                        st.warning(
                            f"{invalid} invalid student IDs were skipped."
                        )

                    st.rerun()

        except Exception as error:

            st.error(
                f"Could not read CSV: {error}"
            )

    st.divider()

    # ----------------------------------------------
    # OPTION 3: DEMO ATTENDANCE
    # ----------------------------------------------

    st.subheader("Option 3: Simulate attendance")

    st.caption(
        "This creates sample attendance for demonstration purposes."
    )

    if st.button(
        "Generate Demo Attendance",
        key="demo_attendance"
    ):

        demo_present_count = int(len(students) * 0.80)

        selected_students = random.sample(
            students,
            demo_present_count
        )

        set_all_status(
            selected_date_string,
            False
        )

        mark_students_present(
            selected_students,
            selected_date_string
        )

        st.success(
            "Demo attendance generated successfully."
        )

        st.rerun()

    st.divider()

    # ----------------------------------------------
    # OPTION 4: TAP PRESENT OR ABSENT
    # ----------------------------------------------

    st.subheader("Option 4: Tap Present or Absent")

    st.caption(
        "Each tap is saved immediately. No Save button needed."
    )

    # Search students
    search = st.text_input(
        "Search Student ID",
        placeholder="Search S001, S002...",
        key="attendance_search"
    )

    filtered_students = students

    if search.strip():

        search = search.strip().upper()

        filtered_students = [
            student_id
            for student_id in students
            if search in get_student_label(student_id).upper()
        ]

    # Pagination
    page_size = 25

    total_pages = max(
        1,
        (len(filtered_students) + page_size - 1) // page_size
    )

    page_number = st.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
        key="attendance_page"
    )

    start_index = (int(page_number) - 1) * page_size
    end_index = start_index + page_size

    page_students = filtered_students[
        start_index:end_index
    ]

    st.caption(
        f"Showing {start_index + 1 if page_students else 0} "
        f"to {min(end_index, len(filtered_students))} "
        f"of {len(filtered_students)} students."
    )

    # ----------------------------------------------
    # STUDENT ATTENDANCE BUTTONS
    # ----------------------------------------------

    for student_id in page_students:

        label = get_student_label(student_id)

        current_status = attendance.get(student_id)

        col1, col2, col3 = st.columns([2, 1, 1])

        present_key = f"present_{selected_date_string}_{student_id}"
        absent_key = f"absent_{selected_date_string}_{student_id}"

        # Button colours
        st.html(
            f"""
            <style>
            .st-key-{present_key} button {{
                background-color: {
                    "#28a745" if current_status is True else "transparent"
                };
                color: {
                    "white" if current_status is True else "inherit"
                };
                border: 1px solid {
                    "#28a745" if current_status is True else "#cccccc"
                };
            }}

            .st-key-{absent_key} button {{
                background-color: {
                    "#dc3545" if current_status is False else "transparent"
                };
                color: {
                    "white" if current_status is False else "inherit"
                };
                border: 1px solid {
                    "#dc3545" if current_status is False else "#cccccc"
                };
            }}
            </style>
            """
        )

        # Student details
        with col1:

            st.write(f"**{label}**")

            if current_status is True:
                st.caption("Current status: Present")

            elif current_status is False:
                st.caption("Current status: Absent")

            else:
                st.caption("Current status: Not marked")

        # Present button
        with col2:

            st.button(
                "Present",
                key=present_key,
                width="stretch",
                on_click=set_status,
                args=(
                    student_id,
                    selected_date_string,
                    True
                )
            )

        # Absent button
        with col3:

            st.button(
                "Absent",
                key=absent_key,
                width="stretch",
                on_click=set_status,
                args=(
                    student_id,
                    selected_date_string,
                    False
                )
            )

    st.divider()

    # ----------------------------------------------
    # FINAL ATTENDANCE SUMMARY
    # ----------------------------------------------

    latest_present = get_present_count(
        selected_date_string
    )

    st.subheader("Attendance Summary")

    st.metric(
        "Students Present for Lunch",
        latest_present
    )

    st.caption(
        "Attendance is recorded separately for each date."
    )

def get_attendance_dates():
    """Return all saved attendance dates."""

    initialize_database()

    with database() as conn:
        df = pd.read_sql_query(
            """
            SELECT DISTINCT attendance_date
            FROM attendance
            ORDER BY attendance_date DESC
            """,
            conn
        )

    return df["attendance_date"].tolist()
