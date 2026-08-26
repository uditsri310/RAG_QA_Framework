from langchain_chroma import Chroma

from document_loader import load_documents
from chunker import create_chunks
from embeddings import create_embedding_model


# Load documents
documents = load_documents()

# Create chunks
chunks = create_chunks(documents)

# Create embedding model
embeddings = create_embedding_model()


# Create vector store
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)


print("Vector store created successfully!")
print("Total chunks stored:", len(chunks))