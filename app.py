import streamlit as st
import hashlib

from rag import process_pdf, ask_question


# Page configuration
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="centered"
)

st.title("📚 PDF Question Answering Chatbot")

st.write(
    "Upload your PDF and ask questions based on its content."
)


# Initialize session state
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "active_pdf_hash" not in st.session_state:
    st.session_state.active_pdf_hash = None


# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    # Reset previous document when a new PDF is selected
    if current_hash != st.session_state.active_pdf_hash:

        st.session_state.doc_id = None
        st.session_state.chat_history = []
        st.session_state.active_pdf_hash = current_hash

    st.success(f"Uploaded: {uploaded_file.name}")

    # Process PDF button
    if st.button("Process PDF"):

        try:

            with st.spinner(
                "Reading PDF and generating embeddings..."
            ):

                doc_id, message = process_pdf(pdf_bytes)

                st.session_state.doc_id = doc_id

            st.success(message)

        except Exception as e:

            st.error(f"Error processing PDF: {e}")


# Display chatbot after PDF processing
if st.session_state.doc_id:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    # Display previous conversations
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            if chat["sources"]:
                st.caption(
                    "Source pages: "
                    + ", ".join(map(str, chat["sources"]))
                )

    # User question
    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:

                    answer, sources = ask_question(
                        question,
                        st.session_state.doc_id
                    )

                    st.write(answer)

                    if sources:
                        st.caption(
                            "Source pages: "
                            + ", ".join(map(str, sources))
                        )

                    # Save conversation
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error: {e}")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()
