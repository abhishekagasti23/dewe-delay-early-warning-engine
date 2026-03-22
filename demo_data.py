"""
DEWE — Demo Data Generator
Creates realistic synthetic schedule files (MSP XML + Excel) for demo/testing.
Calibrated to UK RIS2 highway programme activity patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
import io

# ─── ACTIVITY TEMPLATES (UK HIGHWAY PROJECT) ─────────────────────────────────

WBS_STRUCTURE = {
    "1": "Programme Management",
    "2": "Design & Engineering",
    "2.1": "Preliminary Design",
    "2.2": "Detailed Design",
    "2.3": "Design Approval (DMRB)",
    "3": "Land & Consents",
    "3.1": "CPO Process",
    "3.2": "Utility Diversions",
    "3.3": "Environmental Permits",
    "4": "Procurement",
    "4.1": "Tender Package 1 (Earthworks)",
    "4.2": "Tender Package 2 (Structures)",
    "4.3": "Contractor Mobilisation",
    "5": "Construction — Earthworks",
    "5.1": "Site Clearance & Topsoil Strip",
    "5.2": "Bulk Earthworks — Cut",
    "5.3": "Bulk Earthworks — Fill",
    "5.4": "Formation Level",
    "6": "Construction — Structures",
    "6.1": "Bridge 1 Foundations",
    "6.2": "Bridge 1 Superstructure",
    "6.3": "Retaining Wall — North",
    "6.4": "Culvert Works",
    "7": "Construction — Pavement",
    "7.1": "Sub-base Layer",
    "7.2": "Binder Course",
    "7.3": "Surface Course",
    "8": "M&E & Technology",
    "8.1": "Variable Message Signs",
    "8.2": "Traffic Monitoring",
    "9": "Testing & Commissioning",
    "9.1": "Pavement Testing",
    "9.2": "Structures Inspection",
    "9.3": "Systems Integration Test",
    "10": "Opening & Handover",
}

ACTIVITIES = [
    # (wbs, name, duration_days, resources, delay_risk_level)
    ("1", "Programme governance & reporting setup", 30, "Programme Manager", "low"),
    ("1", "Stakeholder engagement plan", 14, "Communications Lead", "low"),
    ("1", "Risk register establishment", 10, "Risk Manager", "low"),
    ("2.1", "Route option assessment", 45, "Senior Designer", "medium"),
    ("2.1", "Geotechnical ground investigation", 60, "Geotechnical Engineer", "medium"),
    ("2.1", "Topographical survey", 25, "Survey Team", "low"),
    ("2.2", "Highway alignment design", 90, "Highway Designer", "high"),
    ("2.2", "Drainage design", 60, "Drainage Engineer", "medium"),
    ("2.2", "Structures detailed design", 120, "Structures Engineer", "high"),
    ("2.3", "DMRB Stage 3 assessment", 45, "Principal Designer", "high"),
    ("2.3", "Design approval submission", 20, "Project Manager", "high"),
    ("3.1", "CPO schedule preparation", 30, "Land Agent", "high"),
    ("3.1", "CPO public inquiry", 60, "", "high"),
    ("3.1", "Land acquisition completion", 40, "Legal Team", "high"),
    ("3.2", "Utility survey & records", 20, "Utilities Coordinator", "medium"),
    ("3.2", "BT/Openreach diversion", 90, "BT Contractor", "high"),
    ("3.2", "Gas main diversion — National Grid", 75, "Gas Contractor", "high"),
    ("3.2", "Water main diversion — Anglian", 60, "Water Contractor", "medium"),
    ("3.3", "Environmental Impact Assessment", 90, "Ecologist", "medium"),
    ("3.3", "Flood Risk Assessment", 30, "Flood Risk Engineer", "medium"),
    ("3.3", "Planning permission", 45, "", "high"),
    ("4.1", "Tender package 1 preparation", 30, "Commercial Manager", "low"),
    ("4.1", "ITT issue — earthworks", 20, "Commercial Manager", "low"),
    ("4.1", "Tender evaluation — earthworks", 25, "Commercial Team", "medium"),
    ("4.1", "Contract award — earthworks", 10, "Commercial Manager", "medium"),
    ("4.2", "Tender package 2 preparation", 30, "Commercial Manager", "low"),
    ("4.2", "Contract award — structures", 10, "Commercial Manager", "medium"),
    ("4.3", "Contractor site establishment", 20, "Main Contractor", "medium"),
    ("4.3", "Plant & equipment mobilisation", 15, "Main Contractor", "low"),
    ("5.1", "Site clearance — Phase 1", 20, "Earthworks Contractor", "low"),
    ("5.1", "Topsoil strip — northern section", 25, "Earthworks Contractor", "low"),
    ("5.2", "Bulk excavation — Cut 1", 45, "Earthworks Contractor", "medium"),
    ("5.2", "Bulk excavation — Cut 2", 60, "Earthworks Contractor", "high"),
    ("5.3", "Fill placement — embankment north", 50, "Earthworks Contractor", "medium"),
    ("5.3", "Fill placement — embankment south", 45, "Earthworks Contractor", "medium"),
    ("5.4", "Subgrade preparation", 30, "Earthworks Contractor", "medium"),
    ("6.1", "Bridge 1 pile testing", 10, "Piling Contractor", "medium"),
    ("6.1", "Bridge 1 piling works", 35, "Piling Contractor", "high"),
    ("6.1", "Bridge 1 pile caps & abutments", 40, "Structures Contractor", "high"),
    ("6.2", "Bridge 1 deck formwork", 25, "Structures Contractor", "medium"),
    ("6.2", "Bridge 1 deck concrete pour", 10, "Structures Contractor", "medium"),
    ("6.2", "Bridge 1 deck finishing", 20, "Structures Contractor", "low"),
    ("6.3", "Retaining wall foundations", 30, "Structures Contractor", "high"),
    ("6.3", "Retaining wall precast panels", 45, "Structures Contractor", "high"),
    ("6.4", "Culvert excavation", 20, "Civil Contractor", "medium"),
    ("6.4", "Culvert installation", 15, "Civil Contractor", "low"),
    ("7.1", "Capping layer", 20, "Pavement Contractor", "low"),
    ("7.1", "Sub-base layer — Type 1", 25, "Pavement Contractor", "low"),
    ("7.2", "Binder course laying", 20, "Pavement Contractor", "medium"),
    ("7.3", "Surface course laying", 15, "Pavement Contractor", "medium"),
    ("7.3", "Road markings & studs", 10, "Pavement Contractor", "low"),
    ("8.1", "VMS gantry foundations", 20, "M&E Contractor", "medium"),
    ("8.1", "VMS installation & cabling", 25, "M&E Contractor", "high"),
    ("8.2", "Traffic monitoring installation", 20, "M&E Contractor", "medium"),
    ("9.1", "Pavement core testing", 10, "Testing Lab", "low"),
    ("9.2", "Structures inspection & sign-off", 15, "Inspector", "medium"),
    ("9.3", "ITS systems integration", 20, "Systems Integrator", "high"),
    ("10", "Statutory undertaker sign-off", 10, "", "high"),
    ("10", "Inspectors of Works final check", 5, "Inspector", "medium"),
    ("10", "Opening ceremony & handover", 3, "Programme Manager", "low"),
]


def generate_demo_excel(seed: int = 42) -> bytes:
    """Generate a realistic Excel schedule tracker."""
    rng = np.random.default_rng(seed)
    data_date = datetime(2025, 1, 15)  # data date: mid-construction
    project_start = data_date - timedelta(days=365)

    rows = []
    act_id = 1000
    running_start = project_start

    for wbs, name, dur, resource, risk in ACTIVITIES:
        gap = int(rng.integers(0, 15))
        planned_start = running_start + timedelta(days=gap)
        planned_finish = planned_start + timedelta(days=dur)

        # Delay quantum by risk level
        delay_days = 0
        if risk == "high":
            delay_days = int(rng.integers(14, 55)) if rng.random() > 0.2 else 0
        elif risk == "medium":
            delay_days = int(rng.integers(5, 22)) if rng.random() > 0.35 else 0
        else:
            delay_days = int(rng.integers(0, 8)) if rng.random() > 0.6 else 0

        late_offset = int(rng.integers(0, max(1, delay_days // 3 + 1)))
        actual_start = planned_start + timedelta(days=late_offset)
        forecast_finish = planned_finish + timedelta(days=delay_days)

        # Status at data_date
        if forecast_finish < data_date - timedelta(days=14):
            pct = 100.0
        elif planned_start > data_date + timedelta(days=30):
            pct = 0.0
            actual_start = None
        elif actual_start > data_date:
            pct = 0.0
            actual_start = None
        else:
            spi_factor = {"low": rng.uniform(0.90, 1.05),
                          "medium": rng.uniform(0.62, 0.92),
                          "high": rng.uniform(0.38, 0.75)}[risk]
            elapsed = max(0, (data_date - actual_start).days)
            total_plan = max(1, (forecast_finish - actual_start).days)
            pct = min(94, max(2, (elapsed / total_plan) * 100 * spi_factor))

        # Float
        if risk == "high" and delay_days > 20:
            base_float = int(rng.integers(-10, 5))
        elif risk == "high":
            base_float = int(rng.integers(-2, 15))
        elif risk == "medium":
            base_float = int(rng.integers(4, 28))
        else:
            base_float = int(rng.integers(12, 50))

        rows.append({
            "Activity ID": f"A{act_id}",
            "Activity Name": name,
            "WBS": wbs,
            "Planned Start": planned_start.strftime("%d/%m/%Y"),
            "Planned Finish": planned_finish.strftime("%d/%m/%Y"),
            "Actual Start": actual_start.strftime("%d/%m/%Y") if actual_start else "",
            "Forecast Finish": forecast_finish.strftime("%d/%m/%Y"),
            "Duration": dur,
            "% Complete": round(pct, 1),
            "Total Float": base_float,
            "Resources": resource,
        })
        running_start = planned_start + timedelta(days=int(rng.integers(5, 22)))
        act_id += 10

    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Schedule", index=False)
        # Add a metadata sheet
        meta = pd.DataFrame({
            "Field": ["Project", "Client", "Data Date", "Programme", "Contract Value"],
            "Value": ["A303 Stonehenge Bypass", "National Highways", data_date.strftime("%d/%m/%Y"),
                      "RIS2 Capital Delivery", "£1.7B"],
        })
        meta.to_excel(writer, sheet_name="Project Info", index=False)
    return buf.getvalue()


def generate_demo_msp_xml(seed: int = 42) -> bytes:
    """Generate a minimal but valid MS Project XML file."""
    rng = np.random.default_rng(seed)
    data_date = datetime(2025, 1, 15)
    project_start = data_date - timedelta(days=365)

    root = ET.Element("Project", xmlns="http://schemas.microsoft.com/project")
    ET.SubElement(root, "Title").text = "A66 Northern Trans-Pennine — MSP Schedule"
    ET.SubElement(root, "StatusDate").text = data_date.strftime("%Y-%m-%dT00:00:00")

    tasks_el = ET.SubElement(root, "Tasks")

    uid = 1
    current_date = project_start

    for wbs, name, dur, resource, risk in ACTIVITIES[:30]:  # MSP XML subset
        delay_days = {"low": 0, "medium": int(rng.integers(0, 10)),
                      "high": int(rng.integers(5, 35))}[risk]
        if rng.random() < 0.3:
            delay_days = 0

        planned_start = current_date + timedelta(days=int(rng.integers(0, 15)))
        planned_finish = planned_start + timedelta(days=dur)
        actual_start = planned_start + timedelta(days=int(rng.integers(0, max(1, delay_days))))
        forecast_finish = planned_finish + timedelta(days=delay_days)

        elapsed = max(0, (data_date - actual_start).days)
        pct = min(100, max(0, (elapsed / max(1, dur)) * 100 * rng.uniform(0.75, 1.0)))
        if actual_start > data_date:
            pct = 0.0

        slack_hrs = max(-40, (20 - delay_days) * 8 + int(rng.integers(-16, 16)))

        task = ET.SubElement(tasks_el, "Task")
        ET.SubElement(task, "UID").text = str(uid)
        ET.SubElement(task, "WBS").text = wbs
        ET.SubElement(task, "Name").text = name
        ET.SubElement(task, "Duration").text = f"PT{dur * 8}H0M0S"
        ET.SubElement(task, "Start").text = actual_start.strftime("%Y-%m-%dT08:00:00")
        ET.SubElement(task, "Finish").text = forecast_finish.strftime("%Y-%m-%dT17:00:00")
        ET.SubElement(task, "BaselineStart").text = planned_start.strftime("%Y-%m-%dT08:00:00")
        ET.SubElement(task, "BaselineFinish").text = planned_finish.strftime("%Y-%m-%dT17:00:00")
        ET.SubElement(task, "PercentComplete").text = str(round(pct))
        ET.SubElement(task, "TotalSlack").text = str(max(0, slack_hrs))

        if resource:
            ras = ET.SubElement(task, "ResourceAssignments")
            ra = ET.SubElement(ras, "ResourceAssignment")
            ET.SubElement(ra, "ResourceName").text = resource

        uid += 1
        current_date = planned_start + timedelta(days=int(rng.integers(5, 20)))

    tree = ET.ElementTree(root)
    buf = io.StringIO()
    tree.write(buf, encoding="unicode", xml_declaration=True)
    return buf.getvalue().encode("utf-8")
