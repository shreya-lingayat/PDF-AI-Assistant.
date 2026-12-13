
import streamlit as st

from pdf_processor import extract_pdf_text, split_documents
from vector_store import create_vector_store
from chatbot import generate_answer
from summarizer import summarize_pdf


st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF AI Assistant")

st.caption(
    "Summarize PDFs and ask questions using a local AI model."
)


# Initialize session state
if "documents" not in st.session_state:
    st.session_state.documents = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "summary" not in st.session_state:
    st.session_state.summary = None


# Sidebar
with st.sidebar:

    st.header("Upload Documents")

    pdf_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process PDFs", disabled=not pdf_files):

        with st.spinner("Extracting PDF text..."):

            documents = extract_pdf_text(pdf_files)

            if not documents:
                st.error("No selectable text found in PDFs.")

            else:
                chunks = split_documents(documents)

                with st.spinner("Creating FAISS vector store..."):

                    vector_store = create_vector_store(chunks)

                st.session_state.documents = documents
                st.session_state.vector_store = vector_store
                st.session_state.chat_history = []
                st.session_state.summary = None

                st.success(
                    f"Processed {len(pdf_files)} PDF(s) "
                    f"into {len(chunks)} chunks."
                )


# Main content
if st.session_state.documents:

    tab1, tab2 = st.tabs(
        ["PDF Summarizer", "Chat with PDFs"]
    )

    # SUMMARIZATION TAB
    with tab1:

        st.subheader("Generate PDF Summary")

        if st.button("Summarize PDF"):

            with st.spinner("Generating summary..."):

                summary = summarize_pdf(
                    st.session_state.documents
                )

                st.session_state.summary = summary

        if st.session_state.summary:

            st.markdown("### Summary")

            st.write(st.session_state.summary)

    # CHATBOT TAB
    with tab2:

        st.subheader("Ask questions about your PDFs")

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask something about your documents..."
        )

        if question:

            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching documents..."):

                    answer, sources = generate_answer(
                        st.session_state.vector_store,
                        question,
                        st.session_state.chat_history[:-1]
                    )

                st.markdown(answer)

                if sources:

                    with st.expander("View retrieved sources"):

                        for source in sources:

                            st.write(
                                f"📄 {source['source']} "
                                f"— Page {source['page']}"
                            )

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

else:

    st.info("Upload and process PDFs to get started.")
