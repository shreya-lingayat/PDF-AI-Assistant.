
from langchain_ollama import OllamaLLM

from vector_store import retrieve_documents


def get_llm():

    return OllamaLLM(
        model="llama3.2:3b",
        temperature=0.1,
        num_ctx=4096
    )


def generate_answer(vector_store, question, chat_history):

    relevant_docs = retrieve_documents(
        vector_store,
        question,
        k=4
    )

    context_parts = []

    for i, doc in enumerate(relevant_docs, start=1):

        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"Source {i}: {source}, Page {page}\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    history = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history[-8:]
    )

    prompt = f"""
    You are a helpful PDF question-answering assistant.

    Answer using the provided PDF context.

    If the answer is not present in the context,
    clearly say that the information was not found
    in the uploaded documents.

    Do not invent facts.

    Conversation history:
    {history or "No previous conversation"}

    PDF context:
    {context}

    User question:
    {question}

    Answer:
    """

    llm = get_llm()

    answer = llm.invoke(prompt)

    sources = []

    for doc in relevant_docs:

        source_info = {
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page")
        }

        if source_info not in sources:
            sources.append(source_info)

    return answer, sources
