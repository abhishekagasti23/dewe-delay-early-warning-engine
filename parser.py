"""
DEWE — Delay Early Warning Engine
Schedule Parser: handles MS Project XML, Primavera P6 XER, and Excel formats
"""

import pandas as pd
import numpy as np
import xml.etree.ElementTree as ET
import io
import re
from datetime import datetime, timedelta


# ─── MS PROJECT XML PARSER ────────────────────────────────────────────────────

def parse_msp_xml(file_content: bytes) -> pd.DataFrame:
    """Parse MS Project .xml export into a standardised activity DataFrame."""
    root = ET.fromstring(file_content)
    ns = {"ms": "http://schemas.microsoft.com/project"}

    # Try with namespace first, then without
    tasks = root.findall(".//ms:Task", ns)
    if not tasks:
        tasks = root.findall(".//Task")
        ns = {}

    def tag(name):
        return f"ms:{name}" if ns else name

    records = []
    for task in tasks:
        uid = task.findtext(tag("UID"), namespaces=ns if ns else None) or ""
        name = task.findtext(tag("Name"), namespaces=ns if ns else None) or ""
        if not name or name.lower() in ("project summary", ""):
            continue

        # Dates
        start_str = task.findtext(tag("Start"), namespaces=ns if ns else None) or ""
        finish_str = task.findtext(tag("Finish"), namespaces=ns if ns else None) or ""
        bl_start_str = task.findtext(tag("BaselineStart"), namespaces=ns if ns else None) or ""
        bl_finish_str = task.findtext(tag("BaselineFinish"), namespaces=ns if ns else None) or ""

        def parse_dt(s):
            for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d"):
                try:
                    return datetime.strptime(s[:19], fmt)
                except Exception:
                    pass
            return None

        start = parse_dt(start_str)
        finish = parse_dt(finish_str)
        bl_start = parse_dt(bl_start_str)
        bl_finish = parse_dt(bl_finish_str)

        duration_raw = task.findtext(tag("Duration"), namespaces=ns if ns else None) or ""
        # MSP duration is PT{n}H format
        duration_days = 0
        m = re.match(r"PT(\d+(?:\.\d+)?)H", duration_raw or "")
        if m:
            duration_days = float(m.group(1)) / 8
        elif start and finish:
            duration_days = max(0, (finish - start).days)

        pct_complete = float(task.findtext(tag("PercentComplete"), namespaces=ns if ns else None) or 0)
        total_float = float(task.findtext(tag("FreeSlack"), namespaces=ns if ns else None) or
                            task.findtext(tag("TotalSlack"), namespaces=ns if ns else None) or 0) / 480  # minutes→days

        wbs = task.findtext(tag("WBS"), namespaces=ns if ns else None) or ""
        level = len(wbs.split(".")) if wbs else 1

        resources = []
        for ra in task.findall(f".//{tag('ResourceAssignment')}", ns if ns else {}):
            rname = ra.findtext(tag("ResourceName"), namespaces=ns if ns else None)
            if rname:
                resources.append(rname)

        records.append({
            "activity_id": uid,
            "activity_name": name,
            "wbs": wbs,
            "wbs_level": level,
            "planned_start": bl_start or start,
            "planned_finish": bl_finish or finish,
            "actual_start": start,
            "forecast_finish": finish,
            "duration_days": round(duration_days, 1),
            "pct_complete": pct_complete,
            "total_float_days": round(total_float, 1),
            "resources": ", ".join(resources) if resources else "",
            "source_format": "MSP_XML",
        })

    df = pd.DataFrame(records)
    return _standardise(df)


# ─── PRIMAVERA P6 XER PARSER ──────────────────────────────────────────────────

def parse_p6_xer(file_content: bytes) -> pd.DataFrame:
    """Parse Primavera P6 .xer export."""
    text = file_content.decode("utf-8", errors="replace")
    tables = {}
    current_table = None
    current_cols = []

    for line in text.splitlines():
        if line.startswith("%T"):
            current_table = line[2:].strip()
            tables[current_table] = []
            current_cols = []
        elif line.startswith("%F"):
            current_cols = line[2:].strip().split("\t")
        elif line.startswith("%R") and current_table and current_cols:
            vals = line[2:].strip().split("\t")
            row = dict(zip(current_cols, vals + [""] * (len(current_cols) - len(vals))))
            tables[current_table].append(row)

    task_df = pd.DataFrame(tables.get("TASK", []))
    if task_df.empty:
        return pd.DataFrame()

    def parse_xer_date(s):
        if not s:
            return None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(s.strip()[:16], fmt)
            except Exception:
                pass
        return None

    records = []
    for _, r in task_df.iterrows():
        name = r.get("task_name", "") or r.get("task_code", "")
        if not name:
            continue

        planned_start = parse_xer_date(r.get("target_start_date") or r.get("start_date"))
        planned_finish = parse_xer_date(r.get("target_end_date") or r.get("end_date"))
        actual_start = parse_xer_date(r.get("act_start_date"))
        forecast_finish = parse_xer_date(r.get("reend_date") or r.get("end_date"))

        dur = 0
        try:
            dur = float(r.get("target_drtn_hr_cnt", 0) or 0) / 8
        except Exception:
            pass

        pct = 0.0
        try:
            pct = float(r.get("phys_complete_pct", 0) or 0)
        except Exception:
            pass

        tf = 0.0
        try:
            tf = float(r.get("total_float_hr_cnt", 0) or 0) / 8
        except Exception:
            pass

        records.append({
            "activity_id": r.get("task_code", ""),
            "activity_name": name,
            "wbs": r.get("wbs_id", ""),
            "wbs_level": 2,
            "planned_start": planned_start,
            "planned_finish": planned_finish,
            "actual_start": actual_start,
            "forecast_finish": forecast_finish,
            "duration_days": round(dur, 1),
            "pct_complete": pct,
            "total_float_days": round(tf, 1),
            "resources": "",
            "source_format": "P6_XER",
        })

    return _standardise(pd.DataFrame(records))


# ─── EXCEL PARSER ─────────────────────────────────────────────────────────────

EXCEL_COL_ALIASES = {
    "activity_id":      ["id", "task id", "activity id", "activity_id", "uid"],
    "activity_name":    ["name", "task name", "activity name", "activity", "description"],
    "planned_start":    ["baseline start", "planned start", "bl start", "target start"],
    "planned_finish":   ["baseline finish", "planned finish", "bl finish", "target finish"],
    "actual_start":     ["actual start", "start"],
    "forecast_finish":  ["forecast finish", "current finish", "finish", "end"],
    "duration_days":    ["duration", "duration (days)", "planned duration"],
    "pct_complete":     ["% complete", "percent complete", "pct complete", "% done"],
    "total_float_days": ["float", "total float", "free float", "slack"],
    "wbs":              ["wbs", "wbs code", "phase"],
    "resources":        ["resources", "resource names", "assigned to"],
}

def _match_col(df_cols, aliases):
    lower = {c.lower().strip(): c for c in df_cols}
    for alias in aliases:
        if alias in lower:
            return lower[alias]
    return None

def parse_excel(file_content: bytes) -> pd.DataFrame:
    """Parse Excel schedule tracker with fuzzy column matching."""
    xl = pd.ExcelFile(io.BytesIO(file_content))
    # Pick the sheet most likely to be a schedule
    sheet = xl.sheet_names[0]
    for s in xl.sheet_names:
        if any(k in s.lower() for k in ("schedule", "activity", "task", "programme", "wbs")):
            sheet = s
            break

    raw = xl.parse(sheet, header=None)
    # Find header row (first row with >3 non-null string cells)
    header_row = 0
    for i, row in raw.iterrows():
        non_null = row.dropna()
        str_cells = [v for v in non_null if isinstance(v, str)]
        if len(str_cells) >= 3:
            header_row = i
            break

    df = xl.parse(sheet, header=header_row)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")

    mapped = {}
    for field, aliases in EXCEL_COL_ALIASES.items():
        col = _match_col(df.columns.tolist(), aliases)
        if col:
            mapped[field] = df[col]
        else:
            mapped[field] = pd.Series([None] * len(df))

    result = pd.DataFrame(mapped)
    result["source_format"] = "EXCEL"

    # Parse dates
    for dcol in ["planned_start", "planned_finish", "actual_start", "forecast_finish"]:
        result[dcol] = pd.to_datetime(result[dcol], errors="coerce", dayfirst=True)

    for ncol in ["pct_complete", "total_float_days", "duration_days"]:
        result[ncol] = pd.to_numeric(result[ncol], errors="coerce").fillna(0)

    result["activity_name"] = result["activity_name"].astype(str).str.strip()
    result = result[result["activity_name"].notna() & (result["activity_name"] != "") & (result["activity_name"] != "nan")]

    return _standardise(result)


# ─── STANDARDISE & FEATURE ENGINEERING ───────────────────────────────────────

def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all required columns exist and types are correct."""
    required = {
        "activity_id": "", "activity_name": "", "wbs": "", "wbs_level": 1,
        "planned_start": None, "planned_finish": None,
        "actual_start": None, "forecast_finish": None,
        "duration_days": 0.0, "pct_complete": 0.0, "total_float_days": 0.0,
        "resources": "", "source_format": "UNKNOWN",
    }
    for col, default in required.items():
        if col not in df.columns:
            df[col] = default

    df["activity_id"] = df["activity_id"].astype(str).str.strip()
    df["activity_name"] = df["activity_name"].astype(str).str.strip()
    df["pct_complete"] = pd.to_numeric(df["pct_complete"], errors="coerce").fillna(0).clip(0, 100)
    df["total_float_days"] = pd.to_numeric(df["total_float_days"], errors="coerce").fillna(0)
    df["duration_days"] = pd.to_numeric(df["duration_days"], errors="coerce").fillna(0)

    # Remove summary / milestone rows with zero duration (optional — keep milestones)
    df = df[df["activity_name"].str.len() > 0].copy()
    df = df.reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame, data_date: datetime = None) -> pd.DataFrame:
    """
    Compute delay-predictive features from standardised schedule data.
    All features are grounded in earned value / schedule theory.
    """
    if data_date is None:
        data_date = datetime.now()

    df = df.copy()

    # ── 1. Schedule Variance (days) ──────────────────────────────────────────
    # Positive = ahead, Negative = behind
    df["schedule_variance_days"] = np.where(
        df["forecast_finish"].notna() & df["planned_finish"].notna(),
        (df["planned_finish"] - df["forecast_finish"]).dt.days,
        0.0
    )

    # ── 2. Float consumption rate ────────────────────────────────────────────
    # Fraction of original float remaining (lower = more critical)
    df["float_criticality"] = np.where(
        df["duration_days"] > 0,
        1.0 - (df["total_float_days"] / (df["duration_days"] + 1)),
        0.5
    ).clip(0, 1)

    # ── 3. Schedule Performance Index (SPI) proxy ───────────────────────────
    # Earned duration / Planned duration at data date
    df["planned_duration_elapsed"] = np.where(
        df["planned_start"].notna() & df["planned_finish"].notna(),
        ((data_date - df["planned_start"]).dt.days /
         (df["planned_finish"] - df["planned_start"]).dt.days.replace(0, 1)).clip(0, 1),
        0.0
    )
    # SPI for in-progress activities
    spi_active = np.where(
        df["planned_duration_elapsed"] > 0.05,
        (df["pct_complete"] / 100) / df["planned_duration_elapsed"].replace(0, 0.01),
        1.0
    ).clip(0, 2)
    # SPI signal for not-started / future: degrade if float is negative or schedule variance is bad
    spi_notstarted = np.clip(
        1.0 + np.where(df["total_float_days"] < 0, df["total_float_days"] / 20.0, 0.0)
        + np.where(df["schedule_variance_days"] < -7, df["schedule_variance_days"] / 60.0, 0.0),
        0.25, 1.0
    )
    # SPI for completed: reflect whether they finished late
    spi_done = np.clip(
        1.0 + np.where(df["schedule_variance_days"] < -5, df["schedule_variance_days"] / 50.0, 0.0),
        0.3, 1.0
    )
    df["spi_proxy"] = np.where(
        df["pct_complete"] == 100, spi_done,
        np.where((df["pct_complete"] > 0) & (df["pct_complete"] < 100), spi_active,
                 spi_notstarted)
    ).clip(0, 2)

    # ── 4. Days until planned finish ─────────────────────────────────────────
    df["days_to_planned_finish"] = np.where(
        df["planned_finish"].notna(),
        (df["planned_finish"] - data_date).dt.days,
        999
    )

    # ── 5. Activity not started but should have ──────────────────────────────
    df["late_start_flag"] = (
        df["actual_start"].isna() &
        df["planned_start"].notna() &
        (df["planned_start"] < data_date)
    ).astype(int)

    # ── 6. Duration risk (long activities = more uncertainty) ────────────────
    df["duration_risk"] = np.log1p(df["duration_days"]) / 6  # normalised ~0–1

    # ── 7. WBS depth (deeper = more operational = higher day-to-day risk) ────
    df["wbs_depth"] = df["wbs"].apply(
        lambda w: len(str(w).split(".")) if pd.notna(w) and w else 2
    ).clip(1, 6) / 6

    # ── 8. Completion momentum ───────────────────────────────────────────────
    # Ratio of pct complete to expected complete — fast drop = delay signal
    df["completion_momentum"] = np.where(
        df["planned_duration_elapsed"] > 0.1,
        (df["pct_complete"] / 100) /
        df["planned_duration_elapsed"].replace(0, 0.01),
        1.0
    ).clip(0, 2)

    # ── 9. Near-critical flag ─────────────────────────────────────────────────
    df["near_critical"] = (df["total_float_days"] <= 5).astype(int)
    df["critical"] = (df["total_float_days"] <= 0).astype(int)

    # ── 10. Contractor performance proxy ─────────────────────────────────────
    # Flag if resources field is empty (resource-unloaded tasks = higher risk)
    df["resource_unloaded"] = (
        df["resources"].isna() | (df["resources"].astype(str).str.strip() == "")
    ).astype(int)

    # ── Causal tag (rule-based, interpretable) ────────────────────────────────
    df["causal_tag"] = df.apply(_assign_causal_tag, axis=1)

    return df


def _assign_causal_tag(row) -> str:
    tags = []
    if row.get("late_start_flag", 0):
        tags.append("Late start — activity not commenced")
    if row.get("total_float_days", 99) <= 0:
        tags.append("Critical path — zero float")
    elif row.get("total_float_days", 99) <= 5:
        tags.append("Near-critical — float <5 days")
    if row.get("spi_proxy", 1.0) < 0.75:
        tags.append("Low SPI — behind planned progress")
    if row.get("schedule_variance_days", 0) < -14:
        tags.append("Forecast overrun >2 weeks vs baseline")
    if row.get("resource_unloaded", 0):
        tags.append("Resource not assigned")
    return " | ".join(tags) if tags else "On track"


# ─── AUTO-DETECT FORMAT ───────────────────────────────────────────────────────

def parse_schedule(filename: str, content: bytes) -> pd.DataFrame:
    ext = filename.lower().split(".")[-1]
    if ext == "xml":
        return parse_msp_xml(content)
    elif ext == "xer":
        return parse_p6_xer(content)
    elif ext in ("xlsx", "xls", "csv"):
        if ext == "csv":
            df = pd.read_csv(io.BytesIO(content))
            df.columns = [str(c).strip().lower() for c in df.columns]
            return _standardise(df)
        return parse_excel(content)
    else:
        raise ValueError(f"Unsupported format: {ext}. Supported: .xml (MSP), .xer (P6), .xlsx/.csv")
