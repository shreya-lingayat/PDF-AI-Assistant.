
# PDF AI Assistant

A local AI-powered PDF Summarizer and Question Answering
application built using Python, Streamlit, LangChain,
Ollama, Hugging Face and FAISS.

## Features

- Upload multiple PDF documents.
- Extract text from PDFs.
- Split documents into smaller chunks.
- Generate PDF summaries using an LLM.
- Generate embeddings using Sentence Transformers.
- Store embeddings using FAISS.
- Retrieve relevant chunks using semantic search.
- Ask questions about uploaded PDFs.
- View retrieved PDF filenames and page references.
- Maintain conversational history during a session.

## Technologies

- Python
- Streamlit
- LangChain
- Ollama
- Hugging Face Sentence Transformers
- FAISS
- PyPDF

## Architecture

PDF Upload -> Text Extraction -> Chunking

Summarization:
Chunks -> LLM -> Summary

Question Answering:
Chunks -> Embeddings -> FAISS
-> Similarity Search -> Retrieved Context
-> LLM -> Answer

## Installation

1. Clone the repository.

2. Create a virtual environment.

3. Install dependencies:

   pip install -r requirements.txt

4. Install Ollama.

5. Download the model:

   ollama pull llama3.2:3b

6. Run the application:

   streamlit run app.py

## Future Improvements

- OCR support for scanned PDFs.
- Persistent vector storage.
- Better source citations.
- Improved retrieval using reranking.
- Support for more document formats.
