import random
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "canteen_attendance.db"

MAX_STUDENTS = 500


def get_connection():
    return sqlite3.connect(DB_PATH)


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


def get_present_count(selected_date):
    """Return the number of students present on a date.

    Returns None if no attendance has been saved for that date.
    """

    date_string = selected_date.isoformat()

    with get_connection() as conn:

        present = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE attendance_date = ?
            AND present = 1
            """,
            (date_string,)
        ).fetchone()[0]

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

    return int(present)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def parse_student_id(text):
    """Convert 'S006', 's6' or '6' into the integer 6. Invalid -> None."""

    text = str(text).strip().upper()

    if text.startswith("S"):
        text = text[1:]

    if not text.isdigit():
        return None

    return int(text)


def ensure_rows(conn, date_string):
    """Give every registered student a row (absent) for the date."""

    conn.execute(
        """
        INSERT OR IGNORE INTO attendance
        (attendance_date, student_id, present)
        SELECT ?, id, 0 FROM students
        """,
        (date_string,)
    )


def set_status(date_string, student_id, present):
    """Save one student's status immediately (used by the buttons)."""

    with get_connection() as conn:

        ensure_rows(conn, date_string)

        conn.execute(
            """
            UPDATE attendance
            SET present = ?
            WHERE attendance_date = ? AND student_id = ?
            """,
            (int(present), date_string, int(student_id))
        )


def set_all_status(date_string, present):
    """Mark every registered student present or absent."""

    with get_connection() as conn:

        ensure_rows(conn, date_string)

        conn.execute(
            """
            UPDATE attendance
            SET present = ?
            WHERE attendance_date = ?
            """,
            (int(present), date_string)
        )


def mark_students_present(date_string, student_ids):
    """Mark the given student IDs present for a date.

    Returns (number marked present, list of unknown IDs).
    """

    with get_connection() as conn:

        registered = {
            row[0]
            for row in conn.execute("SELECT id FROM students")
        }

        valid = sorted({i for i in student_ids if i in registered})
        unknown = sorted({i for i in student_ids if i not in registered})

        ensure_rows(conn, date_string)

        conn.executemany(
            """
            UPDATE attendance
            SET present = 1
            WHERE attendance_date = ? AND student_id = ?
            """,
            [(date_string, i) for i in valid]
        )

    return len(valid), unknown


# --------------------------------------------------
# STYLE FOR THE PRESENT / ABSENT BUTTONS
# --------------------------------------------------

ATTENDANCE_CSS = """
<style>
    [class*="st-key-pres_"] button,
    [class*="st-key-abs_"] button {
        min-height: 2rem;
        padding: .2rem .7rem;
        border-radius: 8px;
        background: #ffffff;
        border: 1px solid #d5d9cf;
        color: #8a948c;
        font-weight: 500;
    }

    [class*="st-key-pres_"][class*="_on"] button {
        background: #1f6b4e;
        border-color: #1f6b4e;
        color: #ffffff;
        font-weight: 600;
    }

    [class*="st-key-abs_"][class*="_on"] button {
        background: #c0392b;
        border-color: #c0392b;
        color: #ffffff;
        font-weight: 600;
    }

    [class*="st-key-pres_"][class*="_off"] button:hover {
        border-color: #1f6b4e;
        color: #1f6b4e;
    }

    [class*="st-key-abs_"][class*="_off"] button:hover {
        border-color: #c0392b;
        color: #c0392b;
    }

    .att-id {
        padding-top: .35rem;
        font-weight: 600;
        color: #1d2b24;
    }

    .att-head {
        color: #667168;
        font-size: .85rem;
        padding-bottom: .2rem;
        border-bottom: 1px solid #e0e2d9;
        margin-bottom: .3rem;
    }
</style>
"""


# --------------------------------------------------
# ATTENDANCE PAGE
# --------------------------------------------------

def render_attendance_page():

    initialize_database()

    st.markdown(ATTENDANCE_CSS, unsafe_allow_html=True)

    if "att_version" not in st.session_state:
        st.session_state.att_version = 0

    st.title("Student Attendance")
    st.write(
        "Register anonymous student IDs and capture lunch "
        "attendance by ID check-in, file upload or by tapping "
        "Present / Absent."
    )

    # --------------------------------
    # REGISTER STUDENTS
    # --------------------------------

    st.subheader("Register Students")

    with st.form("register_students"):
        number = st.number_input(
            "Number of students to register",
            min_value=1,
            max_value=MAX_STUDENTS,
            value=1,
            step=1
        )

        register = st.form_submit_button("Register Students")

    if register:

        registered_ok = False

        with get_connection() as conn:

            current_count = conn.execute(
                "SELECT COUNT(*) FROM students"
            ).fetchone()[0]

            remaining = MAX_STUDENTS - current_count

            if remaining <= 0:
                st.warning(
                    f"Maximum of {MAX_STUDENTS} students already registered."
                )

            elif int(number) > remaining:
                st.error(
                    f"Only {remaining} more students can be registered."
                )

            else:
                conn.executemany(
                    "INSERT INTO students DEFAULT VALUES",
                    [()] * int(number)
                )
                registered_ok = True

        # Rerun only after the database transaction is committed.
        if registered_ok:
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
    # OPTION 1: ID CHECK-IN
    # --------------------------------

    st.markdown("#### Option 1: ID check-in (type or scan)")

    st.caption(
        "A barcode/QR scanner types the student ID into this box "
        "and presses Enter, so each scan is saved instantly."
    )

    with st.form("id_checkin", clear_on_submit=True):

        scanned = st.text_input(
            "Student ID",
            placeholder="e.g. S006"
        )

        checkin = st.form_submit_button("Check In")

    if checkin and scanned.strip():

        student_number = parse_student_id(scanned)

        if student_number is None:
            st.error(f"'{scanned}' is not a valid ID. Use a format like S006.")

        else:
            marked, unknown = mark_students_present(
                date_string,
                [student_number]
            )

            if marked:
                st.success(
                    f"S{student_number:03d} checked in for "
                    f"{selected_date.strftime('%d %B %Y')}."
                )
            else:
                st.error(f"S{student_number:03d} is not registered.")

    # --------------------------------
    # OPTION 2: FILE UPLOAD
    # --------------------------------

    st.markdown("#### Option 2: Upload check-in file (CSV)")

    st.caption(
        "Upload a CSV exported from a scanner or register. It needs a "
        "column named student_id with values like S001, S002."
    )

    uploaded = st.file_uploader(
        "Check-in CSV",
        type=["csv"],
        key=f"upload_{st.session_state.att_version}"
    )

    if uploaded is not None:

        if st.button("Apply Check-ins from File"):

            try:
                checkin_df = pd.read_csv(uploaded)

                column = next(
                    (
                        c for c in checkin_df.columns
                        if c.strip().lower() == "student_id"
                    ),
                    None
                )

                if column is None:
                    st.error("The CSV must have a column named student_id.")

                else:
                    parsed = [
                        parse_student_id(v)
                        for v in checkin_df[column].dropna()
                    ]

                    ids = [i for i in parsed if i is not None]

                    marked, unknown = mark_students_present(
                        date_string,
                        ids
                    )

                    st.success(f"{marked} students marked present from the file.")

                    if unknown or len(ids) < len(parsed):
                        st.warning(
                            "Some rows were skipped because the ID was "
                            "invalid or not registered."
                        )

                    st.session_state.att_version += 1

            except Exception as exc:
                st.error(f"Could not read the file: {exc}")

    # --------------------------------
    # DEMO HELPER
    # --------------------------------

    with st.expander("Demo helper: simulate check-ins"):

        st.caption(
            "For demonstration only. Randomly marks students present "
            "to imitate a day of scanner check-ins."
        )

        simulate_count = st.number_input(
            "Students to simulate as present",
            min_value=1,
            max_value=len(students),
            value=min(400, len(students)),
            step=1
        )

        if st.button("Simulate Check-ins"):

            chosen = random.sample(
                students["id"].tolist(),
                int(simulate_count)
            )

            set_all_status(date_string, 0)
            marked, _ = mark_students_present(date_string, chosen)

            st.success(f"{marked} students simulated as present.")

    # --------------------------------
    # OPTION 3: PRESENT / ABSENT BUTTONS
    # --------------------------------

    st.markdown("#### Option 3: Tap Present or Absent")

    st.caption("Each tap is saved immediately. No Save button needed.")

    b1, b2 = st.columns(2)
    b1.button(
    "Mark everyone present",
    icon=":material/check_circle:",
    width="stretch",
    on_click=set_all_status,
    args=(date_string, 1)
)
    b2.button(
    "Mark everyone absent",
    icon=":material/cancel:",
    width="stretch",
    on_click=set_all_status,
    args=(date_string, 0)
)

    f1, f2 = st.columns([2, 1])

    search = f1.text_input(
        "Find a student",
        placeholder="e.g. S045"
    )

    page_size = f2.selectbox(
        "Rows per page",
        [10, 25, 50],
        index=1
    )

    view = students

    if search.strip():
        view = students[
            students["Student ID"].str.contains(
                search.strip().upper(),
                na=False
            )
        ]

    if view.empty:

        st.info("No student matches that ID.")

    else:

        total_pages = max(1, -(-len(view) // page_size))

        page_number = st.number_input(
            f"Page (1 to {total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )

        start = (int(page_number) - 1) * page_size
        page_rows = view.iloc[start:start + page_size]

        # Current saved status for this date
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

        status_map = dict(
            zip(existing["student_id"], existing["present"])
        )

        head = st.columns([1.3, 1.2, 1.2, 3])
        head[0].markdown(
            '<div class="att-head">Student</div>',
            unsafe_allow_html=True
        )
        head[1].markdown(
            '<div class="att-head">Present</div>',
            unsafe_allow_html=True
        )
        head[2].markdown(
            '<div class="att-head">Absent</div>',
            unsafe_allow_html=True
        )

        for _, student in page_rows.iterrows():

            student_id = int(student["id"])
            is_present = bool(status_map.get(student_id, 0))

            row = st.columns([1.3, 1.2, 1.2, 3])

            row[0].markdown(
                f'<div class="att-id">{student["Student ID"]}</div>',
                unsafe_allow_html=True
            )

            row[1].button(
                "Present",
                icon=":material/check_circle:",
                key=f"pres_{student_id}_{'on' if is_present else 'off'}",
                on_click=set_status,
                args=(date_string, student_id, 1),
                width="stretch"
            )

            row[2].button(
                "Absent",
                icon=":material/cancel:",
                key=f"abs_{student_id}_{'off' if is_present else 'on'}",
                on_click=set_status,
                args=(date_string, student_id, 0),
                width="stretch"
            )

        st.caption(
            f"Showing {start + 1} to {start + len(page_rows)} "
            f"of {len(view)} students."
        )

    # --------------------------------
    # ATTENDANCE SUMMARY
    # --------------------------------

    st.divider()

    saved_count = get_present_count(selected_date)
    present_count = saved_count if saved_count is not None else 0
    absent_count = len(students) - present_count

    col1, col2, col3 = st.columns(3)

    col1.metric("🟢 Present", present_count)
    col2.metric("🔴 Absent", absent_count)
    col3.metric("Total", len(students))