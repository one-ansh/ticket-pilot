"""
tools.py  –  Deterministic structured filtering over tickets.json.

All ticket data is loaded ONCE via a module-level cache.
Filtering logic is pure Python — no LLM involved.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from config import TICKETS_JSON
from utils import PRIORITY_RANK, normalize_priority, normalize_state, normalize_ticket


# ── Data loader (singleton) ────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_tickets() -> list[dict]:
    """Read and normalize tickets.json exactly once per process."""
    with open(TICKETS_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    return [normalize_ticket(t) for t in raw]


def get_all_tickets() -> list[dict]:
    return _load_tickets()


# ── Filter extraction ──────────────────────────────────────────────────────────

_PRIORITY_KEYWORDS = {
    "critical": "Critical",
    "high":     "High",
    "medium":   "Medium",
    "low":      "Low",
    "p1":       "Critical",
    "p2":       "High",
    "p3":       "Medium",
    "p4":       "Low",
}

_STATE_KEYWORDS = {
    "open":        "Open",
    "closed":      "Closed",
    "in progress": "In Progress",
    "inprogress":  "In Progress",
    "pending":     "Pending",
    "resolved":    "Resolved",
}


def extract_filters(query: str) -> dict[str, Any]:
    """
    Parse a natural-language query into a filter dict with keys:
        priority, state, number, partner, assignment_group
    Values are None when not detected.
    """
    q = query.lower()
    filters: dict[str, Any] = {
        "priority":         None,
        "state":            None,
        "number":           None,
        "partner":          None,
        "assignment_group": None,
    }

    # Priority
    for kw, label in _PRIORITY_KEYWORDS.items():
        if kw in q:
            filters["priority"] = label
            break

    # State  (check 'in progress' before single-word states)
    for kw, label in _STATE_KEYWORDS.items():
        if kw in q:
            filters["state"] = label
            break

    # Ticket number  (e.g. CS0626700)
    m = re.search(r"\b(cs\d{6,})\b", q)
    if m:
        filters["number"] = m.group(1).upper()

    # Partner name  (rough substring match against known partners)
    known_partners = {t["partner_name"].lower() for t in get_all_tickets() if t["partner_name"]}
    for p in known_partners:
        if p and p in q:
            # find original-case partner name
            filters["partner"] = next(
                t["partner_name"] for t in get_all_tickets() if t["partner_name"].lower() == p
            )
            break

    # Assignment group
    known_groups = {t["assignment_group"].lower() for t in get_all_tickets() if t["assignment_group"]}
    for g in known_groups:
        if g and g in q:
            filters["assignment_group"] = next(
                t["assignment_group"] for t in get_all_tickets() if t["assignment_group"].lower() == g
            )
            break

    return filters


# ── Filtering ──────────────────────────────────────────────────────────────────

def filter_tickets(filters: dict[str, Any]) -> list[dict]:
    """Return tickets matching all non-None filter values."""
    tickets = get_all_tickets()
    results = []

    for t in tickets:
        if filters.get("number") and t["number"].upper() != filters["number"]:
            continue
        if filters.get("priority") and t["priority"] != filters["priority"]:
            continue
        if filters.get("state") and t["state"] != filters["state"]:
            continue
        if filters.get("partner") and t["partner_name"].lower() != filters["partner"].lower():
            continue
        if filters.get("assignment_group") and t["assignment_group"].lower() != filters["assignment_group"].lower():
            continue
        results.append(t)

    return results


# ── Formatting ─────────────────────────────────────────────────────────────────

def format_tickets_table(tickets: list[dict]) -> str:
    """Return a compact text table of ticket metadata."""
    if not tickets:
        return "No matching tickets found."

    lines = [
        f"{'Number':<12} {'Priority':<10} {'State':<14} {'Partner':<16} {'Group':<22} Subject",
        "-" * 100,
    ]
    for t in tickets:
        lines.append(
            f"{t['number']:<12} {t['priority']:<10} {t['state']:<14} "
            f"{t['partner_name'][:14]:<16} {t['assignment_group'][:20]:<22} {t['subject']}"
        )
    return "\n".join(lines)


def get_most_critical_ticket() -> dict | None:
    """Return the highest-priority (then first-found) ticket."""
    tickets = get_all_tickets()
    if not tickets:
        return None
    return min(tickets, key=lambda t: PRIORITY_RANK.get(t["priority"], 99))
