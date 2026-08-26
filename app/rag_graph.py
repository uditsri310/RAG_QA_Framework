from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from retriever import retrieve_context
from llm import ask_llm


class RAGState(TypedDict):
    question: str
    retrieved_contexts: list[str]
    context: str
    answer: str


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

graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

rag_graph = graph.compile()