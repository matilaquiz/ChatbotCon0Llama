from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


"""los embenndings son una representación numérica de un texto, que captura su significado semántico. En este caso, se utiliza el modelo "sentence-transformers/all-MiniLM-L6-v2" para generar embeddings de los documentos, lo que permite realizar búsquedas de similitud y recuperar información relevante en función de las preguntas del usuario."""

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

"""Esto NO vuelve a leer el PDF
Esto hace
Cargá la base vectorial que ya existe en la carpeta IA
Es como abrir una base de datos ya creada."""

vectorstore = Chroma(
    persist_directory="IA",
    embedding_function=embeddings
    
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 5}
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
llm = OllamaLLM(model="phi3")

print("🤖 Chatbot listo. Escribí 'salir' para terminar.\n")

while True:
    pregunta = input("🧠 Pregunta: ")

    if pregunta.lower() == "salir":
        print("👋 Chau!")
        break
    
    """"Aqui estás haciendo una búsqueda de similitud en la base de datos vectorial utilizando la pregunta del usuario como consulta. La función similarity_search devuelve los documentos más relevantes (en este caso, los 3 más similares) que coinciden con la pregunta. Estos documentos se utilizan luego para construir el contexto que se le dará al modelo de lenguaje para generar una respuesta informada. """
    
    """docs = vectorstore.similarity_search(pregunta, k=3)"""
    

    docs = retriever.invoke(pregunta)

   
    if not docs:
        print("❌ No encontré información.\n")
        continue

    contexto = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Usando SOLO la siguiente información, respondé de forma clara y corta.
Si la información no es suficiente para responder la pregunta,
respondé exactamente: "No hay información suficiente en el documento."

Información:
{contexto}

Pregunta:
{pregunta}
"""

    respuesta = llm.invoke(prompt)

    print("\n🤖 Respuesta:")
    print(respuesta)
    print("-" * 50)