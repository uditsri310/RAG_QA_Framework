from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from retriever import retrieve_context
from llm import ask_llm
from guardrails import check_input


class RAGState(TypedDict):
    question: str
    retrieved_contexts: list[str]
    context: str
    answer: str
    guardrail_result: bool


def guardrail_node(state: RAGState):

    allowed = check_input(state["question"])

    return {
        "guardrail_result": allowed
    }


def guardrail_router(state: RAGState):

    if state["guardrail_result"]:
        return "retrieve"

    return "blocked"


def blocked_node(state: RAGState):

    return {
        "answer": "Request blocked by security guardrail."
    }


def retrieve_node(state: RAGState):

    documents = retrieve_context(state["question"])

    retrieved_contexts = [
        document.page_content
        for document in documents
    ]

    context = "\n\n".join(retrieved_contexts)

    return {
        "retrieved_contexts": retrieved_contexts,
        "context": context
    }


def generate_node(state: RAGState):

    answer = ask_llm(
        question=state["question"],
        context=state["context"]
    )

    return {
        "answer": answer
    }


graph = StateGraph(RAGState)

graph.add_node("guardrail", guardrail_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)
graph.add_node("blocked", blocked_node)

graph.add_edge(START, "guardrail")

graph.add_conditional_edges(
    "guardrail",
    guardrail_router,
    {
        "retrieve": "retrieve",
        "blocked": "blocked"
    }
)

graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)
graph.add_edge("blocked", END)

rag_graph = graph.compile()