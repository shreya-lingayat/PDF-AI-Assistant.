
from langchain_community.vectorstores import FAISS

from embeddings import get_embedding_model


def create_vector_store(chunks):

    embeddings = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store


def retrieve_documents(vector_store, question, k=4):

    relevant_documents = vector_store.similarity_search(
        question,
        k=k
    )

    return relevant_documents
