from langchain_community.document_loaders import Docx2txtLoader


def load_documents():
    loader = Docx2txtLoader("data/AI Book.docx")
    documents = loader.load()

    return documents