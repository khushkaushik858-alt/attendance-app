
import pandas as pd
import numpy as np
import io
from typing import BinaryIO


MONTH_DAYS = 30  # salary is calculated on a 30-day month basis


def load_salary_table(salary_file, filename: str = ""):
    """Read optional salary list (CSV or XLSX) with employee id + monthly salary."""
    if salary_file is None:
        return None
    if filename.lower().endswith((".xlsx", ".xls")):
        sal = pd.read_excel(salary_file)
    else:
        sal = pd.read_csv(salary_file)
    sal.columns = [str(c).strip().lower().replace(" ", "_") for c in sal.columns]
    id_col = next((c for c in ["employee_id", "emp_code", "alpha_emp_code", "employee_code", "emp_id"] if c in sal.columns), None)
    pay_col = next((c for c in ["monthly_salary", "salary"] if c in sal.columns), None)
    if id_col is None or pay_col is None:
        raise ValueError(
            "Salary file needs two columns: employee_id and monthly_salary "
            f"(found: {', '.join(sal.columns)})"
        )
    out = pd.DataFrame({
        "employee_id": sal[id_col].astype(str).str.strip(),
        "monthly_salary": pd.to_numeric(sal[pay_col], errors="coerce"),
    }).drop_duplicates("employee_id")
    return out


def build_monthly_register(df: pd.DataFrame, salary_df) -> pd.DataFrame:
    """One row per employee per month: payable value for day 1..31, totals, salary."""
    reg = df[df["month"].notna()].copy()
    reg["day"] = pd.to_datetime(reg["date"], errors="coerce").dt.day
    reg = reg[reg["day"].notna()]
    reg["day"] = reg["day"].astype(int)
    keys = ["employee_id", "employee_name", "designation", "month"]

    grid = (
        reg.pivot_table(index=keys, columns="day", values="payable_day", aggfunc="first")
        .reindex(columns=range(1, 32))
    )
    grid.columns = [str(d) for d in grid.columns]
    grid = grid.reset_index()

    counts = (
        reg.groupby(keys)
        .agg(
            present_days=("attendance_status", lambda x: (x == "P").sum()),
            weekly_offs=("attendance_status", lambda x: (x == "WO").sum()),
            absent_days=("attendance_status", lambda x: (x == "A").sum()),
            total_deduction_days=("day_deduction", "sum"),
        )
        .reset_index()
    )
    out = grid.merge(counts, on=keys, how="left")
    out["month"] = out["month"].astype(str)
    out = out.sort_values(["employee_id", "month"]).reset_index(drop=True)

    day_cols = [str(d) for d in range(1, 32)]
    out["payable_days"] = out[day_cols].sum(axis=1)
    out["employee_id"] = out["employee_id"].astype(str).str.strip()

    if salary_df is not None:
        out = out.merge(salary_df, on="employee_id", how="left")
    else:
        out["monthly_salary"] = np.nan
    out["per_day_salary"] = np.nan
    out["net_salary"] = np.nan
    out.insert(0, "sr_no", range(1, len(out) + 1))
    return out


def write_register_sheet(writer, register: pd.DataFrame):
    """Write the register and add live Excel formulas for per-day and net salary."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    sheet_name = "Monthly_Register"
    register.to_excel(writer, sheet_name=sheet_name, index=False)
    ws = writer.sheets[sheet_name]
    cols = list(register.columns)
    col = {name: get_column_letter(i + 1) for i, name in enumerate(cols)}

    for r in range(2, len(register) + 2):
        sal = f"{col['monthly_salary']}{r}"
        pay = f"{col['payable_days']}{r}"
        per_day = f"{col['per_day_salary']}{r}"
        ws[per_day] = f'=IF({sal}="","",ROUND({sal}/{MONTH_DAYS},2))'
        ws[f"{col['net_salary']}{r}"] = f'=IF({sal}="","",ROUND({per_day}*MIN({pay},{MONTH_DAYS}),2))'
        ws[per_day].number_format = "#,##0.00"
        ws[f"{col['net_salary']}{r}"].number_format = "#,##0.00"
        ws[sal].number_format = "#,##0.00"
        ws[sal].fill = PatternFill("solid", start_color="FFF2CC")

    header_font = Font(name="Arial", bold=True)
    for c in ws[1]:
        c.font = header_font
        c.alignment = Alignment(horizontal="center")
    for i, name in enumerate(cols, start=1):
        width = 4.5 if name.isdigit() else max(12, min(28, len(str(name)) + 4))
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = ws[f"{col['month']}2"].offset(column=1)

    note_row = len(register) + 3
    ws[f"A{note_row}"] = (
        f"Notes: day columns show the payable value for each date (1 = full day, 0.5 = half day, 0 = absent/deducted). "
        f"Net salary = monthly_salary / {MONTH_DAYS} x payable_days (capped at {MONTH_DAYS}). "
        f"Yellow monthly_salary cells can be typed or edited; per-day and net salary update automatically."
    )
    ws[f"A{note_row}"].font = Font(name="Arial", italic=True)


def process_attendance(file_obj: BinaryIO, salary_file=None, salary_filename: str = "") -> bytes:
    # STEP 1: LOAD DATA
    df = pd.read_csv(file_obj, skiprows=2)

    # STEP 2: CLEAN & STANDARDIZE COLUMNS
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(r'[^\x00-\x7F]+', '', regex=True)
    )
    df = df.rename(columns={
        "SR+A3:R24 NO": "sr_no",
        "ALPHA EMP CODE": "employee_id",
        "EMP FULL NAME": "employee_name",
        "DESIG NAME": "designation",
        "ON DATE": "date",
        "SHIFT START TIME": "shift_start",
        "SHIFT END TIME": "shift_end",
        "ACTUAL IN TIME": "punch_in_raw",
        "ACTUAL OUT TIME": "punch_out_raw",
        "DURATION": "worked_duration",
        "AB LEAVE": "attendance_status"
    })

    # STEP 3: NORMALIZE STATUS
    df["attendance_status"] = (
        df["attendance_status"].astype(str).str.strip().str.upper()
    )

    # STEP 4: DATE HANDLING
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["date"] = df.groupby("employee_id")["date"].ffill()
    df["month"] = df["date"].dt.to_period("M")

    # STEP 5: SAFE TIME EXTRACTION
    def extract_time(val):
        if pd.isna(val):
            return pd.NaT
        try:
            return pd.to_datetime(val, errors="coerce").time()
        except Exception:
            return pd.NaT

    df["punch_in_time"] = df["punch_in_raw"].apply(extract_time)
    df["punch_out_time"] = df["punch_out_raw"].apply(extract_time)

    # STEP 6: BUILD REAL DATETIME
    df["punch_in"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["punch_in_time"].astype(str),
        errors="coerce"
    )
    df["punch_out"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["punch_out_time"].astype(str),
        errors="coerce"
    )
    df.loc[df["punch_out"] < df["punch_in"], "punch_out"] += pd.Timedelta(days=1)

    # STEP 7: WORKED HOURS
    df["working_hours"] = (df["punch_out"] - df["punch_in"]).dt.total_seconds() / 3600
    worked_hours_fallback = pd.to_timedelta(df["worked_duration"], errors="coerce").dt.total_seconds() / 3600
    df["working_hours"] = df["working_hours"].fillna(worked_hours_fallback)
    df["working_hours"] = df["working_hours"].replace([np.nan, np.inf, -np.inf], 0)

    # STEP 8: WORKING DAY FLAG
    df["working_day"] = df["attendance_status"] == "P"

    # STEP 9: OFFICE TIME RULES
    SHIFT_START = pd.to_datetime("10:00 AM").time()
    GRACE_LIMIT = pd.to_datetime("10:15 AM").time()
    FLEX_LIMIT = pd.to_datetime("11:00 AM").time()

    def is_within_grace(punch, working_day):
        return bool(working_day and punch and SHIFT_START < punch <= GRACE_LIMIT)

    def is_late_beyond_grace(punch, working_day):
        return bool(working_day and punch and punch > GRACE_LIMIT)

    def is_within_flex(punch, working_day):
        return bool(working_day and punch and GRACE_LIMIT < punch <= FLEX_LIMIT)

    df["within_grace"] = df.apply(lambda r: is_within_grace(r["punch_in_time"], r["working_day"]), axis=1)
    df["late_beyond_grace"] = df.apply(lambda r: is_late_beyond_grace(r["punch_in_time"], r["working_day"]), axis=1)
    df["within_flex"] = df.apply(lambda r: is_within_flex(r["punch_in_time"], r["working_day"]), axis=1)

    # STEP 10: GRACE COUNTS
    df["grace_count"] = df.groupby(["employee_id", "month"])["within_grace"].cumsum()
    df["grace_violation"] = df["grace_count"] > 4

   
       # STEP 11a: Flex eligibility based on average hours (only working days)
    avg_hours = (
        df[df["working_day"]]
        .groupby("employee_id")["working_hours"]
        .transform("mean")
    )
    df["flex_eligible"] = avg_hours >= 9.5

    # STEP 11: DEDUCTION ENGINE (sequential logic with flex)
    def calculate_deduction(row):
        if not row["working_day"]:
            return 0.0

        # Hours rule always applies
        if row["working_hours"] < 8:
            base_deduction = 1.0
        elif 8 <= row["working_hours"] < 9:
            base_deduction = 0.5
        else:
            base_deduction = 0.0

        # Grace first
        if row["within_grace"]:
            if not row["grace_violation"]:
                return base_deduction
            elif row["flex_eligible"] and row["within_flex"]:
                return base_deduction
            else:
                return max(base_deduction, 0.5)

        # Flex next
        if row["within_flex"] and row["flex_eligible"]:
            return base_deduction

        # Late beyond grace
        if row["late_beyond_grace"] and row["grace_violation"]:
            if row["working_hours"] < 9:
                return 1.0
            else:
                return max(base_deduction, 0.5)

        return base_deduction

    df["day_deduction"] = df.apply(calculate_deduction, axis=1)

    # STEP 12: PAYABLE DAY
    df["payable_day"] = 0.0
    df.loc[df["attendance_status"] == "WO", "payable_day"] = 1.0
    df.loc[df["attendance_status"] == "A", "payable_day"] = 0.0
    df.loc[df["attendance_status"] == "P", "payable_day"] = 1.0 - df["day_deduction"]
    df["payable_day"] = df["payable_day"].clip(0, 1)

    # STEP 13: CLEAN OUTPUT FORMAT
    df["date"] = df["date"].dt.date
    df["punch_in"] = df["punch_in"].fillna("").astype(str)
    df["punch_out"] = df["punch_out"].fillna("").astype(str)
    df.insert(0, "sr_no_fixed", range(1, len(df) + 1))

    def get_reason(row):
        reasons = []
        if row["day_deduction"] > 0:
            if row["late_beyond_grace"]:
                reasons.append("Late beyond grace")
            if row["within_flex"] and row["flex_eligible"]:
                reasons.append("Flex applied")
            if row["working_hours"] < 8:
                reasons.append("Working hours < 8")
            elif 8 <= row["working_hours"] < 9:
                reasons.append("Working hours between 8–9")
            if row["grace_violation"]:
                reasons.append("Grace violation > 4")
        return ", ".join(reasons) if reasons else ""

    df["deduction_reason"] = df.apply(get_reason, axis=1)

    df["full_day"] = (df["day_deduction"] == 1.0).astype(float)
    df["half_day"] = (df["day_deduction"] == 0.5).astype(float)

              # STEP 14: EMPLOYEE SUMMARY
    deduction_rows = df[df['day_deduction'] > 0].copy()
    if deduction_rows.empty:
        summary_df = pd.DataFrame(columns=[
            'sr_no', 'employee_id', 'employee_name', 'designation',
            'deduction_dates',
            'total_full_day_deductions', 'total_half_day_deductions', 'total_deductions',
            'grace_violation_count', 'working_hours_less8_count',
            'working_hours_between8to9_count', 'late_beyond_grace_count',
            'flex_eligible', 'avg_working_hours'
        ])
    else:
        deduction_rows['date_formatted'] = pd.to_datetime(
            deduction_rows['date'], errors='coerce'
        ).dt.strftime('%d/%m/%Y')

        # Calculate average working hours only for actual working days
        avg_hours_summary = (
            df[df["working_day"]]
            .groupby("employee_id")["working_hours"]
            .mean()
            .round(1)
        )

        summary_df = (
            deduction_rows
            .groupby(['employee_id', 'employee_name', 'designation', 'flex_eligible'])
            .agg({
                'date_formatted': lambda x: ', '.join(sorted(set(x.dropna()))),
                'full_day': 'sum',
                'half_day': 'sum',
                'day_deduction': 'sum',
                'grace_violation': 'sum',
                'working_hours': [
                    lambda x: (x < 8).sum(),              # count <8 hours
                    lambda x: ((x >= 8) & (x < 9)).sum()  # count between 8–9 hours
                ],
                'late_beyond_grace': 'sum'
            })
            .round(1)
            .reset_index()
        )

        # Flatten MultiIndex columns created by multiple lambdas
        summary_df.columns = [
            'employee_id', 'employee_name', 'designation', 'flex_eligible',
            'deduction_dates',
            'total_full_day_deductions',
            'total_half_day_deductions',
            'total_deductions',
            'grace_violation_count',
            'working_hours_less8_count',
            'working_hours_between8to9_count',
            'late_beyond_grace_count'
        ]

        # Merge in average working hours per employee (only working days)
        summary_df = summary_df.merge(
            avg_hours_summary.rename("avg_working_hours"),
            on="employee_id",
            how="left"
        )

        summary_df.insert(0, "sr_no", range(1, len(summary_df) + 1))

    # STEP 15: EXPORT TO EXCEL
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Full_Attendance', index=False)
        with_deductions = df[df['day_deduction'] > 0]
        if not with_deductions.empty:
            with_deductions.to_excel(writer, sheet_name='With_Deductions', index=False)
        summary_df.to_excel(writer, sheet_name='Employee_Summary', index=False)

        salary_df = load_salary_table(salary_file, salary_filename)
        register_df = build_monthly_register(df, salary_df)
        write_register_sheet(writer, register_df)

    output.seek(0)
    return output.getvalue()

