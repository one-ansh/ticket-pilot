"""
graph.py  –  LangGraph orchestration for Ticket Copilot.

State machine:
    user query
        ↓
    [router]  ──────────┬────────────┬────────────┐
                        ↓            ↓             ↓
                   [tool_node]  [rag_node]  [hybrid_node]
                        └────────────┴─────────────┘
                                     ↓
                               [answer_node]
                                     ↓
                              final response
"""

from __future__ import annotations

import json
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from llm_singleton import get_llm
from rag import retrieve
from tools import (
    extract_filters,
    filter_tickets,
    format_tickets_table,
    get_most_critical_ticket,
)


# ── State schema ───────────────────────────────────────────────────────────────

class TicketState(TypedDict, total=False):
    query:            str
    route:            str          # "tool" | "rag" | "hybrid"
    structured_data:  str          # output from tools
    rag_context:      str          # output from FAISS retrieval
    answer:           str          # final LLM answer


# ── Router ─────────────────────────────────────────────────────────────────────

_TOOL_KEYWORDS = (
    "list", "show", "find", "get", "count", "how many",
    "open tickets", "closed tickets", "high priority", "low priority",
    "critical", "assigned to", "partner", "state",
)

_RAG_KEYWORDS = (
    "summarize", "explain", "what happened", "what was", "what were",
    "instructions", "resolution", "work notes", "comments", "describe",
    "tell me about", "details", "why",
)


def router_node(state: TicketState) -> TicketState:
    q = state["query"].lower()

    has_tool = any(kw in q for kw in _TOOL_KEYWORDS)
    has_rag  = any(kw in q for kw in _RAG_KEYWORDS)

    if has_tool and has_rag:
        route = "hybrid"
    elif has_rag:
        route = "rag"
    else:
        route = "tool"          # default: structured lookup

    return {**state, "route": route}


def route_selector(state: TicketState) -> str:
    return state.get("route", "tool")


# ── Tool node ──────────────────────────────────────────────────────────────────

def tool_node(state: TicketState) -> TicketState:
    query = state["query"]
    q_lower = query.lower()

    # Special case: most critical ticket
    if any(kw in q_lower for kw in ("most critical", "highest priority", "most urgent")):
        ticket = get_most_critical_ticket()
        if ticket:
            data = format_tickets_table([ticket])
        else:
            data = "No tickets found."
    else:
        filters = extract_filters(query)
        matched = filter_tickets(filters)
        data = format_tickets_table(matched)

    return {**state, "structured_data": data}


# ── RAG node ───────────────────────────────────────────────────────────────────

def rag_node(state: TicketState) -> TicketState:
    context = retrieve(state["query"])
    return {**state, "rag_context": context}


# ── Hybrid node ────────────────────────────────────────────────────────────────

def hybrid_node(state: TicketState) -> TicketState:
    # Run both structured and semantic retrieval
    filters = extract_filters(state["query"])
    matched = filter_tickets(filters)
    structured = format_tickets_table(matched)
    context = retrieve(state["query"])
    return {**state, "structured_data": structured, "rag_context": context}


# ── Answer node ────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an enterprise ticket assistant for a software support platform.
Your ONLY data source is the ticket information provided in the user message.
Rules:
- Answer ONLY from the provided structured data and retrieved context.
- Do NOT hallucinate, invent ticket numbers, or make up details.
- If the context is empty, reply exactly: "No relevant data found."
- Keep responses concise and structured.
- For list queries: present ticket number, priority, state, partner, group, and subject.
- For explanation queries: summarize work notes, resolution notes, or comments.
- Format your response as JSON matching this schema:
  {
    "summary": "one-sentence overview",
    "key_points": ["point 1", "point 2"],
    "tickets": [
      {"number": "...", "priority": "...", "state": "...", "subject": "...", "summary": "..."}
    ]
  }
- If the query is not about tickets or you have no data, set tickets to [] and summarize the issue.
- Never apologize or add conversational filler. Be direct and factual."""


def answer_node(state: TicketState) -> TicketState:
    query            = state.get("query", "")
    structured_data  = state.get("structured_data", "")
    rag_context      = state.get("rag_context", "")

    user_content_parts = [f"User query: {query}\n"]

    if structured_data:
        user_content_parts.append(f"--- Structured ticket data ---\n{structured_data}")
    if rag_context:
        user_content_parts.append(f"--- Semantically retrieved context ---\n{rag_context}")
    if not structured_data and not rag_context:
        user_content_parts.append("(No ticket data available for this query.)")

    user_content = "\n\n".join(user_content_parts)

    llm = get_llm()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    return {**state, "answer": response.content}


# ── Build the graph ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(TicketState)

    g.add_node("router",  router_node)
    g.add_node("tool",    tool_node)
    g.add_node("rag",     rag_node)
    g.add_node("hybrid",  hybrid_node)
    g.add_node("answer",  answer_node)

    g.set_entry_point("router")

    g.add_conditional_edges(
        "router",
        route_selector,
        {"tool": "tool", "rag": "rag", "hybrid": "hybrid"},
    )

    for node in ("tool", "rag", "hybrid"):
        g.add_edge(node, "answer")

    g.add_edge("answer", END)

    return g.compile()


# Module-level compiled graph — build once, reuse forever.
app = build_graph()
