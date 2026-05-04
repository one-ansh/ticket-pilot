"""
tools.py  –  Deterministic structured filtering over tickets.json.

All ticket data is loaded ONCE via a module-level cache.
Filtering logic is pure Python — no LLM involved.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Optional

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
    "in progress": "In Progress",
    "inprogress":  "In Progress",
    "open":        "Open",
    "closed":      "Closed",
    "pending":     "Pending",
    "resolved":    "Resolved",
}

# Exclusion phrases that signal "give me tickets OTHER than X"
_EXCLUSION_PHRASES = (
    "other than", "besides", "except", "excluding",
    "apart from", "different from", "not this", "any other",
)


def extract_ticket_numbers(text: str) -> list[str]:
    """Extract all CS-style ticket numbers from a string."""
    return [m.upper() for m in re.findall(r"\b(cs\d{6,})\b", text.lower())]


def extract_exclusion_numbers(query: str) -> set[str]:
    """
    Return ticket numbers the user wants to EXCLUDE from results.
    Looks for patterns like 'other than CS0631200', 'besides CS0671400', etc.
    """
    q = query.lower()
    excluded: set[str] = set()

    # Explicit exclusion phrase followed (within ~40 chars) by a ticket number
    for phrase in _EXCLUSION_PHRASES:
        if phrase in q:
            # grab everything after the phrase and look for a ticket number
            after = q[q.index(phrase) + len(phrase):]
            nums = re.findall(r"\b(cs\d{6,})\b", after[:60])
            excluded.update(n.upper() for n in nums)

    return excluded


def extract_filters(query: str) -> dict[str, Any]:
    """
    Parse a natural-language query into a filter dict with keys:
        priority, state, number, partner, assignment_group, exclude_numbers
    Values are None / empty-set when not detected.
    """
    q = query.lower()
    filters: dict[str, Any] = {
        "priority":         None,
        "state":            None,
        "number":           None,
        "partner":          None,
        "assignment_group": None,
        "exclude_numbers":  set(),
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

    # Ticket number (single lookup target — first found)
    # Only treat as a "find THIS ticket" if there's no exclusion phrase around it
    all_nums = extract_ticket_numbers(q)
    excluded = extract_exclusion_numbers(query)
    # A number is a lookup target if it's mentioned and NOT only mentioned for exclusion
    lookup_nums = [n for n in all_nums if n not in excluded]
    if lookup_nums and not excluded:
        # Normal "find CS0626700" case
        filters["number"] = lookup_nums[0]
    # If we only have excluded numbers (exclusion-only query), don't set number filter

    filters["exclude_numbers"] = excluded

    # Partner name  (rough substring match against known partners)
    known_partners = {t["partner_name"].lower() for t in get_all_tickets() if t["partner_name"]}
    for p in sorted(known_partners, key=len, reverse=True):   # longest first → avoid prefix collisions
        if p and p in q:
            filters["partner"] = next(
                t["partner_name"] for t in get_all_tickets() if t["partner_name"].lower() == p
            )
            break

    # Assignment group
    known_groups = {t["assignment_group"].lower() for t in get_all_tickets() if t["assignment_group"]}
    for g in sorted(known_groups, key=len, reverse=True):
        if g and g in q:
            filters["assignment_group"] = next(
                t["assignment_group"] for t in get_all_tickets() if t["assignment_group"].lower() == g
            )
            break

    return filters


# ── Filtering ──────────────────────────────────────────────────────────────────

def filter_tickets(filters: dict[str, Any]) -> list[dict]:
    """Return tickets matching all non-None filter values, honouring exclusions."""
    tickets = get_all_tickets()
    excluded = filters.get("exclude_numbers") or set()
    results = []

    for t in tickets:
        if t["number"].upper() in excluded:
            continue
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


# ── Critical-ticket helpers ────────────────────────────────────────────────────

def get_most_critical_ticket(
    exclude: Optional[set[str]] = None,
    state_filter: Optional[str] = None,
) -> dict | None:
    """
    Return the single highest-priority ticket, with optional exclusion and
    state filter so queries like 'most critical OPEN ticket OTHER THAN CS0631200'
    work correctly.
    """
    tickets = get_all_tickets()
    exclude = {n.upper() for n in (exclude or set())}

    candidates = [
        t for t in tickets
        if t["number"].upper() not in exclude
        and (state_filter is None or t["state"] == state_filter)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda t: PRIORITY_RANK.get(t["priority"], 99))


def get_all_critical_tickets(
    exclude: Optional[set[str]] = None,
    state_filter: Optional[str] = None,
) -> list[dict]:
    """
    Return ALL Critical-priority tickets, optionally filtered by state and
    excluding specific ticket numbers.  Sorted by ticket number for stability.
    """
    tickets = get_all_tickets()
    exclude = {n.upper() for n in (exclude or set())}

    return sorted(
        [
            t for t in tickets
            if t["priority"] == "Critical"
            and t["number"].upper() not in exclude
            and (state_filter is None or t["state"] == state_filter)
        ],
        key=lambda t: t["number"],
    )


def get_tickets_by_priority_and_state(
    priority: Optional[str] = None,
    state: Optional[str] = None,
    exclude: Optional[set[str]] = None,
) -> list[dict]:
    """
    General-purpose helper combining priority + state + exclusion.
    Falls back to all tickets if neither filter is set.
    """
    filters: dict[str, Any] = {
        "priority":        priority,
        "state":           state,
        "number":          None,
        "partner":         None,
        "assignment_group": None,
        "exclude_numbers": exclude or set(),
    }
    return filter_tickets(filters)
