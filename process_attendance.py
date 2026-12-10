
import pandas as pd
from pathlib import Path
from calendar import monthrange
import re

# Project paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "hostel_attendance_all.csv"

OUTPUT_RECORDS = BASE_DIR / "data" / "attendance_anonymised_records.csv"
OUTPUT_DAILY = BASE_DIR / "data" / "daily_attendance.csv"


def process_attendance():

    print("Reading attendance CSV...")

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["Month", "Hostel"]
    required_columns += [f"Day_{i}" for i in range(1, 32)]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    records = []

    # Every source row represents a different student.
    for index, row in df.iterrows():

        month_text = str(row["Month"]).strip()

        # Remove the assumed label because both months are confirmed genuine.
        clean_month = re.sub(
            r"\s*\(assumed\)\s*", "", month_text, flags=re.IGNORECASE
        ).strip()

        month_date = pd.to_datetime(
            clean_month, format="%B %Y", errors="coerce"
        )

        if pd.isna(month_date):
            raise ValueError(f"Invalid month at source row {index + 1}: {month_text}")

        student_id = f"S{index + 1:04d}"

        days = monthrange(month_date.year, month_date.month)[1]

        for day in range(1, days + 1):

            value = row[f"Day_{day}"]

            if pd.isna(value) or str(value).strip() == "":
                status = "Unknown"

            else:
                marker = str(value).strip().lower()

                if marker == "signed":
                    status = "Present"
                elif marker == "dash":
                    status = "Dash"
                elif marker == "line":
                    status = "Line"
                else:
                    status = "Unknown"

            records.append({
                "date": (
                    f"{month_date.year:04d}-"
                    f"{month_date.month:02d}-"
                    f"{day:02d}"
                ),
                "student_id": student_id,
                "hostel": row["Hostel"],
                "status": status
            })

    attendance = pd.DataFrame(records)

    # Save anonymised individual attendance records.
    attendance.to_csv(OUTPUT_RECORDS, index=False)

    # Count only Signed/Present entries.
    attendance["present_flag"] = (
        attendance["status"] == "Present"
    ).astype(int)

    # Calculate daily attendance.
    daily = (
        attendance.groupby("date", as_index=False)
        .agg(
            students_present=("present_flag", "sum"),
            roster_records=("student_id", "nunique"),
            dash_entries=("status", lambda x: (x == "Dash").sum()),
            line_entries=("status", lambda x: (x == "Line").sum()),
            unknown_entries=("status", lambda x: (x == "Unknown").sum())
        )
    )

    daily.to_csv(OUTPUT_DAILY, index=False)

    print("\nATTENDANCE PROCESSING COMPLETED!")

    print(f"\nTotal source rows: {len(df)}")
    print(f"Anonymised IDs: {attendance['student_id'].nunique()}")
    print(f"Daily records: {len(daily)}")

    print("\nAttendance status totals:")
    print(attendance["status"].value_counts())

    print("\nDaily attendance preview:")
    print(daily.head(10).to_string(index=False))

    print("\nFiles created:")
    print(OUTPUT_RECORDS)
    print(OUTPUT_DAILY)


if __name__ == "__main__":
    process_attendance()
