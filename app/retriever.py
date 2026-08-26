from langchain_chroma import Chroma

from embeddings import create_embedding_model


# Create embedding model
embeddings = create_embedding_model()


# Load existing vector store
vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)


# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


def retrieve_context(question):
    documents = retriever.invoke(question)

    return documents