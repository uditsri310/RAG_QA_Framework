from retriever import retrieve_context
from llm import ask_llm


def ask_rag(question):

    # Retrieve relevant chunks from vector database
    documents = retrieve_context(question)

    # Convert retrieved documents into context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Send question + retrieved context to LLM
    answer = ask_llm(
        question=question,
        context=context
    )

    return answer