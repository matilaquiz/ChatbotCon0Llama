from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

def ingest():
    """se carga el PDF utilizando PyPDFLoader, se divide el contenido en fragmentos manejables con RecursiveCharacterTextSplitter(en chunks), se generan embeddings para cada fragmento utilizando HuggingFaceEmbeddings, y finalmente se almacena todo en una base de datos vectorial con Chroma. Esto permite que el chatbot pueda realizar búsquedas de similitud y recuperar información relevante en función de las preguntas del usuario."""
    loader=PyPDFLoader("data/empresa_ejemplo_chatbot.pdf")
    documents=loader.load()

    tokens= RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10
    )
    docs=tokens.split_documents(documents)

    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb=Chroma.from_documents(docs, embeddings,persist_directory="IA")

    print("✅ PDF indexado correctamente")

if __name__ == "__main__":
    ingest()
    
