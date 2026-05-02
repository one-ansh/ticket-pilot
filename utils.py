"""
utils.py  –  Shared helpers: HTML cleaning, field normalization, ticket → text.
"""

import re
from typing import Optional

from bs4 import BeautifulSoup

# ── Priority / State normalization ────────────────────────────────────────────

_PRIORITY_MAP = {
    "1 - critical": "Critical",
    "2 - high":     "High",
    "3 - medium":   "Medium",
    "4 - low":      "Low",
    "critical":     "Critical",
    "high":         "High",
    "medium":       "Medium",
    "low":          "Low",
    "p1":           "Critical",
    "p2":           "High",
    "p3":           "Medium",
    "p4":           "Low",
}

PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def clean_html(text: Optional[str]) -> str:
    """Strip HTML / XML tags and collapse whitespace."""
    if not text or not isinstance(text, str):
        return ""
    try:
        soup = BeautifulSoup(text, "lxml")
    except Exception:
        soup = BeautifulSoup(text, "html.parser")
    clean = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", clean).strip()


def normalize_priority(value: Optional[str]) -> str:
    """Map raw priority strings to canonical labels (Critical/High/Medium/Low)."""
    if not value:
        return ""
    return _PRIORITY_MAP.get(str(value).strip().lower(), str(value).strip().title())


def normalize_state(value: Optional[str]) -> str:
    """Title-case the state string."""
    if not value:
        return ""
    return str(value).strip().title()


def normalize_ticket(raw: dict) -> dict:
    """Return a clean, normalized copy of a raw ticket dict."""
    t = dict(raw)
    for field in ("work_notes", "additional_comments", "resolution_notes"):
        t[field] = clean_html(t.get(field, ""))
    t["priority"] = normalize_priority(t.get("priority", ""))
    t["state"]    = normalize_state(t.get("state", ""))
    # Ensure all expected keys exist
    for key in (
        "number", "subject", "partner_name", "state", "priority",
        "assigned_to", "assignment_group", "ici_version",
        "work_notes", "additional_comments", "resolution_notes",
    ):
        t.setdefault(key, "")
    return t


def ticket_to_text(ticket: dict) -> str:
    """
    Build a single rich-text blob from a ticket for embedding.
    Combines structured fields and long-form notes so similarity search
    can retrieve tickets relevant to either metadata or textual content.
    """
    parts = [
        f"Ticket: {ticket.get('number', '')}",
        f"Subject: {ticket.get('subject', '')}",
        f"Partner: {ticket.get('partner_name', '')}",
        f"State: {ticket.get('state', '')}",
        f"Priority: {ticket.get('priority', '')}",
        f"Assigned to: {ticket.get('assigned_to', '')}",
        f"Assignment Group: {ticket.get('assignment_group', '')}",
        f"ICI Version: {ticket.get('ici_version', '')}",
        f"Work Notes: {ticket.get('work_notes', '')}",
        f"Additional Comments: {ticket.get('additional_comments', '')}",
        f"Resolution Notes: {ticket.get('resolution_notes', '')}",
    ]
    return "\n".join(p for p in parts if p.split(": ", 1)[1])
