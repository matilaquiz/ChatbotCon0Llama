from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="IA",
    embedding_function=embeddings
)

"""while True:
    pregunta = input("🧠 Pregunta (o 'salir'): ")

    if pregunta.lower() == "salir":
        break

    resultados = vectorstore.similarity_search(pregunta, k=3)

    for i, doc in enumerate(resultados, 1):
        print(f"\n📄 Resultado {i}:\n{doc.page_content}")"""

"""while True:
    pregunta = input("Pregunta (o 'salir'): ")

    if pregunta.lower() == "salir":
        print("👋 Chau!")
        break

    respuesta = qa_chain.invoke(pregunta)

    print("\n🤖 Respuesta:")
    print(respuesta)
    print("-" * 50)"""
llm = OllamaLLM(model="llama3")

print("🤖 Chatbot listo. Escribí 'salir' para terminar.\n")

while True:
    pregunta = input("🧠 Pregunta: ")

    if pregunta.lower() == "salir":
        print("👋 Chau!")
        break

    docs = vectorstore.similarity_search(pregunta, k=3)

    if not docs:
        print("❌ No encontré información.\n")
        continue

    contexto = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Usando SOLO la siguiente información, respondé de forma clara y corta.

Información:
{contexto}

Pregunta:
{pregunta}
"""

    respuesta = llm.invoke(prompt)

    print("\n🤖 Respuesta:")
    print(respuesta)
    print("-" * 50)