from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

def ingest():
    loader=PyPDFLoader("data/empresa_ejemplo_chatbot.pdf")
    documents=loader.load()

    tokens= RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
    )
    docs=tokens.split_documents(documents)

    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb=Chroma.from_documents(docs, embeddings,persist_directory="IA")

    print("✅ PDF indexado correctamente")

if __name__ == "__main__":
    """ingest()"""
    print(__name__)
