"""
graph.py  –  LangGraph orchestration for Ticket Copilot.

State machine:
    user query
        ↓
    [router]  ──────────┬────────────┬────────────┬──────────────┐
                        ↓            ↓             ↓              ↓
                   [tool_node]  [rag_node]  [hybrid_node]  [advisory_node]
                        └────────────┴─────────────┴──────────────┘
                                     ↓
                               [answer_node]
                                     ↓
                              final response

Routes:
  tool     – structured filtering (list, find, count, show tickets)
  rag      – semantic lookup of a specific past event / ticket
  hybrid   – both structured + semantic
  advisory – user describes a problem and wants a fix/recommendation based
             on similar resolved tickets in the database
"""

from __future__ import annotations

import re
from typing import TypedDict, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from llm_singleton import get_llm
from rag import retrieve, retrieve_for_advisory
from tools import (
    extract_filters,
    extract_exclusion_numbers,
    extract_ticket_numbers,
    filter_tickets,
    format_tickets_table,
    get_most_critical_ticket,
    get_all_critical_tickets,
    get_all_tickets,
)


# ── State schema ───────────────────────────────────────────────────────────────

class TicketState(TypedDict, total=False):
    query:               str
    route:               str                  # "tool" | "rag" | "hybrid" | "advisory"
    structured_data:     str                  # output from tools
    rag_context:         str                  # output from FAISS retrieval
    answer:              str                  # final LLM answer
    history:             list[dict]           # [{role, content}, ...]
    last_ticket_number:  Optional[str]        # last ticket number surfaced


# ── Router ─────────────────────────────────────────────────────────────────────

_TOOL_KEYWORDS = (
    "list", "show", "find", "get", "count", "how many",
    "open tickets", "closed tickets", "high priority", "low priority",
    "critical", "assigned to", "partner", "state", "all tickets",
    "most critical", "highest priority", "most urgent",
    "pending tickets", "resolved tickets",
)

_RAG_KEYWORDS = (
    "summarize", "explain", "what happened", "what was", "what were",
    "instructions", "resolution", "work notes", "comments", "describe",
    "tell me about", "details", "why", "how did", "root cause",
)

# Signals the user has a problem NOW and wants advice from historical data
_ADVISORY_KEYWORDS = (
    "i have", "we have", "i am having", "we are having",
    "i'm having", "we're having", "my issue", "our issue",
    "i'm facing", "we're facing", "i am facing",
    "what might be", "what should i", "what should we",
    "what is the fix", "what's the fix", "what's the best fix",
    "how can i fix", "how do i fix", "how to fix",
    "how can i resolve", "how do i resolve", "how to resolve",
    "how to purge", "how can i purge", "how do i purge",
    "how to clear", "how can i clear",
    "what would fix", "what would resolve",
    "best fix", "recommended fix", "suggested fix",
    "based on our data", "based on past", "based on previous",
    "similar issue", "similar problem", "similar error",
    "what worked before", "what was done before",
)

_PROBLEM_SIGNALS = (
    "issue", "problem", "error", "bug", "failing", "failed",
    "not working", "broken", "stuck", "unable to", "can't", "cannot",
    "timeout", "crash", "down", "missing", "incorrect",
)

# Exclusion phrases
_EXCLUSION_PHRASES = (
    "other than", "besides", "except", "excluding",
    "apart from", "different from", "not this", "any other",
)

_COMPARATIVE_KEYWORDS = (
    "another", "next", "else", "more", "other", "different",
    "second", "third", "instead",
)


def _has_exclusion(q: str) -> bool:
    return any(phrase in q for phrase in _EXCLUSION_PHRASES)


def _has_comparative(q: str) -> bool:
    return any(kw in q for kw in _COMPARATIVE_KEYWORDS)


def _is_advisory(q: str) -> bool:
    """
    True when the user is describing a current problem and wants fix advice
    based on historical ticket data.
    """
    has_advisory_phrase = any(kw in q for kw in _ADVISORY_KEYWORDS)
    has_problem_signal  = any(kw in q for kw in _PROBLEM_SIGNALS)
    # Either an explicit advisory phrase, or first-person + a problem word
    first_person = any(p in q for p in ("i ", "we ", "my ", "our ", "i'm", "we're"))
    return has_advisory_phrase or (first_person and has_problem_signal)


def router_node(state: TicketState) -> TicketState:
    q = state["query"].lower()

    has_tool        = any(kw in q for kw in _TOOL_KEYWORDS)
    has_rag         = any(kw in q for kw in _RAG_KEYWORDS)
    has_exclusion   = _has_exclusion(q)
    has_comparative = _has_comparative(q)
    advisory        = _is_advisory(q)

    # Advisory intent overrides everything else: user has a problem, wants a fix
    if advisory:
        route = "advisory"
    # Exclusion / comparison queries ALWAYS go to tool (structured filtering)
    elif has_exclusion or has_comparative:
        route = "tool"
    elif has_tool and has_rag:
        route = "hybrid"
    elif has_rag and not has_tool:
        route = "rag"
    else:
        route = "tool"   # default: structured lookup

    return {**state, "route": route}


def route_selector(state: TicketState) -> str:
    return state.get("route", "tool")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _wants_list(q: str) -> bool:
    return any(kw in q for kw in ("list", "all", "show all", "give me all", "how many", "count"))


def _wants_open(q: str) -> bool:
    return "open" in q


def _resolve_exclusions(query: str, state: TicketState) -> set[str]:
    """
    Combine explicitly-mentioned exclusion numbers with the last seen ticket
    (when the user says 'any other' or 'other than this' without naming one).
    """
    excluded = extract_exclusion_numbers(query)
    q = query.lower()

    if _has_exclusion(q) and not excluded:
        last = state.get("last_ticket_number")
        if last:
            excluded = {last}

    return excluded


# ── Tool node ──────────────────────────────────────────────────────────────────

def tool_node(state: TicketState) -> TicketState:
    query   = state["query"]
    q_lower = query.lower()

    excluded     = _resolve_exclusions(query, state)
    wants_open   = _wants_open(q_lower)
    state_filter = "Open" if wants_open else None
    is_list      = _wants_list(q_lower)

    # Branch 1: "list / show all critical open tickets"
    if is_list and "critical" in q_lower:
        tickets = get_all_critical_tickets(exclude=excluded, state_filter=state_filter)
        data = format_tickets_table(tickets)

    # Branch 2: "most critical / highest priority / most urgent"
    elif any(kw in q_lower for kw in ("most critical", "highest priority", "most urgent")):
        ticket = get_most_critical_ticket(exclude=excluded, state_filter=state_filter)
        data   = format_tickets_table([ticket]) if ticket else "No tickets found."

    # Branch 3: exclusion / comparison without explicit filter
    elif _has_exclusion(q_lower) or _has_comparative(q_lower):
        ticket = get_most_critical_ticket(exclude=excluded, state_filter=state_filter)
        if ticket:
            data = format_tickets_table([ticket])
        else:
            ticket = get_most_critical_ticket(exclude=excluded)
            data   = format_tickets_table([ticket]) if ticket else "No other tickets found."

    # Branch 4: general structured filter
    else:
        filters  = extract_filters(query)
        filters["exclude_numbers"] = filters.get("exclude_numbers", set()) | excluded
        matched  = filter_tickets(filters)

        # Safety net: if no real constraints matched, return all tickets
        if not matched:
            all_active = {
                k for k, v in filters.items()
                if v and k not in ("exclude_numbers",)
            }
            if not all_active:
                matched = get_all_tickets()

        data = format_tickets_table(matched)

    return {**state, "structured_data": data}


# ── RAG node ───────────────────────────────────────────────────────────────────

def rag_node(state: TicketState) -> TicketState:
    context = retrieve(state["query"])

    # Safety net: if FAISS returned nothing, fall through to structured data
    if not context:
        filters    = extract_filters(state["query"])
        matched    = filter_tickets(filters) or get_all_tickets()[:5]
        structured = format_tickets_table(matched)
        return {**state, "rag_context": context, "structured_data": structured}

    return {**state, "rag_context": context}


# ── Advisory node ──────────────────────────────────────────────────────────────

def _build_advisory_context(hits: list[dict]) -> str:
    """
    Build a resolution-focused context block from raw FAISS hits.
    Each block shows the ticket header + verbatim resolution and work notes
    so the LLM can cite the ACTUAL fix rather than hallucinating one.
    """
    if not hits:
        return ""

    blocks = []
    for h in hits:
        num      = h.get("number", "?")
        subject  = h.get("subject", "")
        priority = h.get("priority", "")
        state    = h.get("state", "")
        res      = h.get("resolution_notes", "").strip()
        work     = h.get("work_notes", "").strip()
        comments = h.get("additional_comments", "").strip()

        lines = [f"=== Ticket {num}: {subject} ===",
                 f"Priority: {priority} | State: {state}"]
        if work:
            lines.append(f"Work Notes:\n{work}")
        if comments:
            lines.append(f"Additional Comments:\n{comments}")
        if res:
            lines.append(f"Resolution Notes (ACTUAL FIX):\n{res}")
        else:
            lines.append("Resolution Notes: (not yet resolved)")

        blocks.append("\n".join(lines))

    return "\n\n" + ("-" * 80 + "\n\n").join(blocks)


def advisory_node(state: TicketState) -> TicketState:
    """
    Semantic retrieval focused on finding SIMILAR past tickets and surfacing
    their ACTUAL resolution notes so the LLM can give grounded fix advice.
    """
    hits    = retrieve_for_advisory(state["query"], k=6)
    context = _build_advisory_context(hits)

    # Also do a plain retrieve in case the metadata fields weren't indexed
    if not hits:
        context = retrieve(state["query"], k=6)

    return {**state, "rag_context": context, "structured_data": ""}


# ── Hybrid node ────────────────────────────────────────────────────────────────

def hybrid_node(state: TicketState) -> TicketState:
    filters  = extract_filters(state["query"])
    excluded = _resolve_exclusions(state["query"], state)
    filters["exclude_numbers"] = filters.get("exclude_numbers", set()) | excluded

    matched    = filter_tickets(filters)
    structured = format_tickets_table(matched) if matched else ""
    context    = retrieve(state["query"])
    return {**state, "structured_data": structured, "rag_context": context}


# ── Answer node ────────────────────────────────────────────────────────────────

# Two separate system prompts: one for lookups, one for advisory queries.

_LOOKUP_SYSTEM_PROMPT = """You are a conversational enterprise ticket assistant for a software support platform.
Your ONLY data source is the ticket information provided in the user message.

Output format rules — follow these strictly:
1. NEVER output JSON. Never use curly braces, arrays, or key-value pairs in your response.
2. For a SINGLE ticket or explanation query: write free-form prose. Lead with the ticket number
   and subject, then explain the situation using ONLY the words and facts in the provided data.
   Do NOT add any facts, escalations, organizational details, or descriptions not present in the data.
3. For a LIST of multiple tickets: output a plain-text table with columns:
   Number | Priority | State | Partner | Subject
   Use a dashed separator line.
4. If the context is empty, state clearly what was searched for and that no results were found.
5. Answer ONLY from the provided data. NEVER hallucinate ticket numbers, subjects, or any details.
6. Be direct and factual. No apologies, no conversational filler, no markdown code fences.
7. Use conversation history to interpret follow-up questions (e.g., "any other?" refers to the last ticket discussed)."""

_ADVISORY_SYSTEM_PROMPT = """You are an enterprise support advisor. The user has described a current problem and wants fix recommendations based on HISTORICAL ticket data from their support database.

CRITICAL RULES — violating these is unacceptable:
1. Your answer MUST be grounded ENTIRELY in the ticket data provided. Do NOT invent any facts.
2. Quote or closely paraphrase the "Work Notes" and "Resolution Notes (ACTUAL FIX)" fields verbatim. These contain the real steps that worked.
3. NEVER mix up tickets. Do not copy escalation details, organizational context, or outcomes from one ticket into a different ticket's answer.
4. If a ticket is still Open (unresolved), say so clearly — do not pretend it has a fix.
5. If multiple similar past tickets are provided, compare their resolutions and synthesize actionable advice, citing each ticket by number.
6. Structure your answer as:
   - "Similar past issue(s) found:" — brief one-line description of each relevant ticket and its state
   - "What was done / recommended fix:" — the ACTUAL steps from resolution/work notes
   - "Caveats:" — if the ticket is still open or only partially resolved, say so
7. NEVER output JSON, markdown code fences, or key-value pairs.
8. Be direct and practical. The user wants to know what to actually do."""


def _extract_last_ticket_number(text: str) -> Optional[str]:
    """Pull the first CS ticket number out of a text blob (table or prose)."""
    m = re.search(r"\b(CS\d{6,})\b", text)
    return m.group(1) if m else None


def answer_node(state: TicketState) -> TicketState:
    query           = state.get("query", "")
    route           = state.get("route", "tool")
    structured_data = state.get("structured_data", "")
    rag_context     = state.get("rag_context", "")
    history         = state.get("history", [])

    # Pick the right system prompt
    system_prompt = _ADVISORY_SYSTEM_PROMPT if route == "advisory" else _LOOKUP_SYSTEM_PROMPT

    user_content_parts = [f"User query: {query}\n"]

    # Include recent conversation history (last 4 user+assistant pairs)
    if history:
        recent   = history[-8:]
        hist_txt = "\n".join(f"[{h['role'].upper()}]: {h['content']}" for h in recent)
        user_content_parts.append(f"--- Conversation history ---\n{hist_txt}")

    if structured_data and structured_data not in ("No matching tickets found.",):
        user_content_parts.append(f"--- Structured ticket data ---\n{structured_data}")
    if rag_context:
        user_content_parts.append(f"--- Ticket data from database ---\n{rag_context}")
    if not structured_data and not rag_context:
        user_content_parts.append("(No ticket data available for this query.)")
    if structured_data == "No matching tickets found." and not rag_context:
        user_content_parts.append(
            "(The structured search returned no tickets matching the given criteria.)"
        )

    user_content = "\n\n".join(user_content_parts)

    llm      = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    answer   = response.content.strip()

    # Update conversation history
    new_history = list(history) + [
        {"role": "user",      "content": query},
        {"role": "assistant", "content": answer},
    ]

    # Track last ticket number mentioned for follow-up resolution
    last_num = _extract_last_ticket_number(structured_data or rag_context or answer)
    if not last_num:
        last_num = state.get("last_ticket_number")

    return {
        **state,
        "answer":             answer,
        "history":            new_history,
        "last_ticket_number": last_num,
    }


# ── Build the graph ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(TicketState)

    g.add_node("router",   router_node)
    g.add_node("tool",     tool_node)
    g.add_node("rag",      rag_node)
    g.add_node("hybrid",   hybrid_node)
    g.add_node("advisory", advisory_node)
    g.add_node("answer",   answer_node)

    g.set_entry_point("router")

    g.add_conditional_edges(
        "router",
        route_selector,
        {"tool": "tool", "rag": "rag", "hybrid": "hybrid", "advisory": "advisory"},
    )

    for node in ("tool", "rag", "hybrid", "advisory"):
        g.add_edge(node, "answer")

    g.add_edge("answer", END)

    return g.compile()


# Module-level compiled graph — build once, reuse forever.
app = build_graph()
