"""
excel_to_json.py
Converts the source Excel export (sn_customservice_case.xlsx) to tickets.json.
Swap column name mappings below to match your real spreadsheet headers.
Run: python data/excel_to_json.py
"""

import json
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

# ── Column mapping: Excel header → normalized field name ─────────────────────
# Edit these keys to match your actual spreadsheet column headers exactly.
COLUMN_MAP = {
    "Number":                    "number",
    "Subject":                   "subject",
    "Partner Name":              "partner_name",
    "State":                     "state",
    "Priority":                  "priority",
    "Assigned to":               "assigned_to",
    "Assignment group":          "assignment_group",
    "Exact ICI Version (Found in Build)": "ici_version",
    "Work notes":                "work_notes",
    "Additional comments":       "additional_comments",
    "Resolution notes":          "resolution_notes",
}

# Priority normalization map
PRIORITY_MAP = {
    "1 - critical": "Critical",
    "2 - high":     "High",
    "3 - medium":   "Medium",
    "4 - low":      "Low",
    "critical":     "Critical",
    "high":         "High",
    "medium":       "Medium",
    "low":          "Low",
}


def clean_html(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    soup = BeautifulSoup(text, "lxml")
    return re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()


def normalize_priority(value: str) -> str:
    return PRIORITY_MAP.get(str(value).strip().lower(), str(value).strip())


def normalize_state(value: str) -> str:
    return str(value).strip().title() if value else ""


def convert(xlsx_path: Path, out_path: Path) -> None:
    print(f"Reading {xlsx_path} ...")
    df = pd.read_excel(xlsx_path, dtype=str)
    df = df.rename(columns=COLUMN_MAP)

    # Keep only mapped columns that exist in the file
    keep = [v for v in COLUMN_MAP.values() if v in df.columns]
    df = df[keep]

    tickets = []
    for _, row in df.iterrows():
        ticket = {}
        for field in keep:
            val = row.get(field, "")
            val = "" if pd.isna(val) else str(val).strip()

            if field in ("work_notes", "additional_comments", "resolution_notes"):
                val = clean_html(val)
            elif field == "priority":
                val = normalize_priority(val)
            elif field == "state":
                val = normalize_state(val)

            ticket[field] = val

        if ticket.get("number"):          # skip rows with no ticket number
            tickets.append(ticket)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2, ensure_ascii=False)

    print(f"✓ Wrote {len(tickets)} tickets → {out_path}")


if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent
    xlsx = BASE / "sn_customservice_case.xlsx"
    out  = BASE / "tickets.json"
    convert(xlsx, out)
