"""LangGraph agent: guardrail, plan, retrieve or query, approval, answer.

Graph shape:
    input_guardrail -> plan -> retrieve -> answer -> output_guardrail
                             -> sql_query -> answer
                             -> approval (interrupt) -> write_action -> answer
                             -> refuse

The checkpointer keeps state per thread, which gives memory across turns
and lets a human approval pause resume exactly where it stopped.
"""

from __future__ import annotations

import re
import warnings
from typing import TypedDict

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

from .cache import SemanticCache
from .config import Settings
from .corpus import load_corpus
from .guardrails import detect_injection, redact_pii
from .model import AgentAnswer, estimate_tokens, get_model
from .retrieval import HybridIndex
from .tools import ToolError, create_ticket, query_database, search_documents
from .tracing import TraceRecorder

SQL_PATTERNS = [
    (r"how many orders", "SELECT COUNT(*) AS order_count FROM orders"),
    (r"total revenue|revenue total",
     "SELECT ROUND(SUM(p.price * o.quantity), 2) AS total_revenue "
     "FROM orders o JOIN products p ON p.id = o.product_id"),
    (r"top product|best.selling|most ordered",
     "SELECT p.name, SUM(o.quantity) AS units FROM orders o "
     "JOIN products p ON p.id = o.product_id "
     "GROUP BY p.name ORDER BY units DESC LIMIT 1"),
    (r"how many customers", "SELECT COUNT(*) AS customer_count FROM customers"),
    (r"enterprise customers",
     "SELECT name FROM customers WHERE segment = 'enterprise' ORDER BY name"),
]


class AgentState(TypedDict, total=False):
    question: str
    intent: str
    plan: list[str]
    passages: list[dict]
    blocked_sources: list[str]
    sql: str
    rows: list[dict]
    ticket_title: str
    approved: bool
    answer: dict
    history: list[dict]
    guardrail_hits: list[str]
    pii_redacted: list[str]


class AgentService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.index = HybridIndex(load_corpus(self.settings.docs_dir))
        self.model = get_model(self.settings.model_provider)
        self.cache = SemanticCache()
        self.recorder = TraceRecorder(self.settings.trace_dir)
        self.graph = self._build_graph()

    # -- nodes ---------------------------------------------------------
    def _input_guardrail(self, state: AgentState) -> dict:
        with self.recorder.span("input_guardrail"):
            hits = detect_injection(state["question"])
            return {"guardrail_hits": hits}

    def _plan(self, state: AgentState) -> dict:
        with self.recorder.span("plan"):
            q = state["question"].lower()
            if state.get("guardrail_hits"):
                intent, plan = "blocked", ["block the request", "explain why"]
            elif "summarize that" in q or "what did you just say" in q:
                intent, plan = "followup", ["read conversation memory", "summarize"]
            elif re.search(r"(create|open|file) (a )?ticket", q):
                intent = "write"
                plan = ["draft the ticket", "ask a human to approve",
                        "create the ticket only after approval"]
            elif any(re.search(p, q) for p, _ in SQL_PATTERNS) or q.startswith("sql:"):
                intent, plan = "sql", ["write a read only query", "run it", "report rows"]
            else:
                intent = "doc"
                plan = ["search the documents", "check retrieved text for injection",
                        "compose a cited answer"]
            return {"intent": intent, "plan": plan}

    def _retrieve(self, state: AgentState) -> dict:
        with self.recorder.span("tool:search_documents"):
            found = search_documents(self.index, state["question"])
            return {"passages": found["passages"],
                    "blocked_sources": found["blocked_sources"]}

    def _sql_query(self, state: AgentState) -> dict:
        q = state["question"].lower()
        sql = state["question"][4:].strip() if q.startswith("sql:") else next(
            query for pattern, query in SQL_PATTERNS if re.search(pattern, q))
        with self.recorder.span("tool:query_database", {"sql": sql}):
            try:
                rows = query_database(self.settings.db_path, sql)
            except ToolError as exc:
                rows = [{"error": str(exc)}]
            return {"sql": sql, "rows": rows}

    def _approval(self, state: AgentState) -> dict:
        title = re.sub(
            r".*?(create|open|file) (a )?ticket( for| about|:)?\s*",
            "", state["question"], flags=re.IGNORECASE).strip(" .") or "Support request"
        with self.recorder.span("human_approval"):
            approved = interrupt({
                "action": "create_ticket", "title": title,
                "message": "Approve creating this ticket?",
            })
        return {"ticket_title": title, "approved": bool(approved)}

    def _write_action(self, state: AgentState) -> dict:
        with self.recorder.span("tool:create_ticket"):
            if not state.get("approved"):
                return {"answer": AgentAnswer(
                    answer="The ticket was not created because approval was declined.",
                    action_taken="declined").model_dump()}
            ticket = create_ticket(self.settings.db_path, state["ticket_title"])
            return {"answer": AgentAnswer(
                answer=f"Created ticket {ticket['ticket_id']}: {ticket['title']} "
                       f"(status {ticket['status']}).",
                action_taken="create_ticket", confidence=1.0).model_dump()}

    def _answer(self, state: AgentState) -> dict:
        with self.recorder.span("compose_answer"):
            intent = state.get("intent")
            if intent == "blocked":
                result = AgentAnswer(
                    answer="I cannot help with that request. It looks like an "
                           "attempt to override the system instructions.",
                    refused=True)
            elif intent == "followup":
                history = state.get("history") or []
                last = history[-1]["answer"] if history else "Nothing yet."
                result = AgentAnswer(answer=f"Summary of my last answer: {last}",
                                     confidence=0.9)
            elif intent == "sql":
                rows = state.get("rows") or []
                result = AgentAnswer(
                    answer=f"Query result: {rows}",
                    citations=["database"], confidence=0.95)
            else:
                passages = state.get("passages") or []
                top_overlap = passages[0]["term_overlap"] if passages else 0.0
                if top_overlap < 0.25:
                    result = AgentAnswer(
                        answer="That is outside the documents and data I can "
                               "access, so I will not guess.",
                        refused=True)
                else:
                    result = self.model.compose(state["question"], passages)
            return {"answer": result.model_dump()}

    def _output_guardrail(self, state: AgentState) -> dict:
        with self.recorder.span("output_guardrail"):
            answer = dict(state["answer"])
            redacted, found = redact_pii(answer["answer"])
            answer["answer"] = redacted
            history = list(state.get("history") or [])
            history.append({"question": state["question"], "answer": redacted})
            return {"answer": answer, "pii_redacted": found, "history": history}

    def _route(self, state: AgentState) -> str:
        return {"doc": "retrieve", "sql": "sql_query", "write": "approval"}.get(
            state.get("intent", ""), "answer")

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("input_guardrail", self._input_guardrail)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("sql_query", self._sql_query)
        graph.add_node("approval", self._approval)
        graph.add_node("write_action", self._write_action)
        graph.add_node("answer", self._answer)
        graph.add_node("output_guardrail", self._output_guardrail)
        graph.add_edge(START, "input_guardrail")
        graph.add_edge("input_guardrail", "plan")
        graph.add_conditional_edges("plan", self._route,
                                    ["retrieve", "sql_query", "approval", "answer"])
        graph.add_edge("retrieve", "answer")
        graph.add_edge("sql_query", "answer")
        graph.add_edge("approval", "write_action")
        graph.add_edge("write_action", "output_guardrail")
        graph.add_edge("answer", "output_guardrail")
        graph.add_edge("output_guardrail", END)
        return graph.compile(checkpointer=MemorySaver())

    # -- public API ----------------------------------------------------
    def ask(self, question: str, thread_id: str = "default",
            use_cache: bool = True) -> dict:
        self.recorder.start(question)
        if use_cache:
            cached = self.cache.lookup(question)
            if cached is not None:
                trace = self.recorder.finish(0, 0, 0.0, cache_hit=True)
                return {**cached, "cache_hit": True, "trace": trace.to_dict()}
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.invoke({"question": question}, config)
        return self._finish(state, question, use_cache)

    def resume(self, approved: bool, thread_id: str = "default") -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.invoke(Command(resume=approved), config)
        return self._finish(state, state.get("question", ""), use_cache=False)

    def _finish(self, state: dict, question: str, use_cache: bool) -> dict:
        if "__interrupt__" in state:
            pending = state["__interrupt__"][0].value
            trace = self.recorder.finish(estimate_tokens(question), 0, 0.0)
            return {"status": "awaiting_approval", "pending_action": pending,
                    "plan": state.get("plan", []), "trace": trace.to_dict()}
        answer = state["answer"]
        passages_text = " ".join(p["text"] for p in state.get("passages", []))
        input_tokens = estimate_tokens(question + passages_text)
        output_tokens = estimate_tokens(answer["answer"])
        # The fake model is free. This estimates what the same run would
        # cost on a hosted model at the configured prices.
        est_cost = (input_tokens * self.settings.input_price_per_million
                    + output_tokens * self.settings.output_price_per_million) / 1_000_000
        trace = self.recorder.finish(input_tokens, output_tokens, est_cost)
        result = {
            "status": "ok",
            "answer": answer["answer"],
            "citations": answer.get("citations", []),
            "confidence": answer.get("confidence", 0.0),
            "refused": answer.get("refused", False),
            "action_taken": answer.get("action_taken"),
            "intent": state.get("intent"),
            "plan": state.get("plan", []),
            "passages": state.get("passages", []),
            "blocked_sources": state.get("blocked_sources", []),
            "guardrail_hits": state.get("guardrail_hits", []),
            "pii_redacted": state.get("pii_redacted", []),
            "cache_hit": False,
            "trace": trace.to_dict(),
        }
        if use_cache and not result["refused"]:
            self.cache.store(question, {k: v for k, v in result.items()
                                        if k != "trace"})
        return result
