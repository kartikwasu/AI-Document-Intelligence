
import streamlit as st
import requests
from pathlib import Path

from database import (
    initialize_database,
    create_conversation,
    get_conversations,
    get_conversation,
    update_title,
    save_document,
    save_message,
    get_messages,
    delete_conversation
)

API_URL = "http://127.0.0.1:8000"

# Page configuration
st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📚",
    layout="wide"
)

# Initialize permanent database
initialize_database()

# Initialize active conversation
if "chat_id" not in st.session_state:

    conversations = get_conversations()

    if conversations:

        st.session_state.chat_id = (
            conversations[0]["id"]
        )

    else:

        st.session_state.chat_id = (
            create_conversation()
        )

# Track currently indexed document
if "indexed_chat_id" not in st.session_state:
    st.session_state.indexed_chat_id = None

chat_id = st.session_state.chat_id

conversation = get_conversation(chat_id)

# Handle missing or deleted conversation
if conversation is None:

    st.session_state.chat_id = create_conversation()

    st.session_state.indexed_chat_id = None

    st.rerun()

# Check backend connection
try:

    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    backend_ready = response.status_code == 200

except requests.exceptions.RequestException:

    backend_ready = False

# PDF processing function
def process_pdf(filename, content):

    st.session_state.indexed_chat_id = None

    response = requests.post(
        f"{API_URL}/upload",
        files={
            "file": (
                filename,
                content,
                "application/pdf"
            )
        },
        timeout=600
    )

    response.raise_for_status()

    return response.json()

# Sidebar
with st.sidebar:

    st.title("📚 AI Assistant")

    if backend_ready:
        st.success("Backend Connected")
    else:
        st.error("Backend Disconnected")

    # New chat button
    if st.button(
        "＋ New Chat",
        use_container_width=True,
        type="primary"
    ):

        st.session_state.chat_id = (
            create_conversation()
        )

        st.session_state.indexed_chat_id = None

        st.rerun()

    st.divider()

    # Document section
    st.subheader("Document Workspace")

    if conversation["document_name"]:

        st.write(
            "📄 " + conversation["document_name"]
        )

        st.caption("Document saved permanently")

        # Restore the document for old conversations
        if st.button(
            "Activate Saved Document",
            use_container_width=True,
            disabled=not backend_ready
        ):

            try:

                path = Path(
                    conversation["document_path"]
                )

                with st.spinner(
                    "Restoring document index..."
                ):

                    process_pdf(
                        conversation["document_name"],
                        path.read_bytes()
                    )

                st.session_state.indexed_chat_id = (
                    chat_id
                )

                st.success("Document activated")

            except Exception as error:

                st.error(str(error))

    else:

        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            key=f"upload_{chat_id}"
        )

        if uploaded_file is not None:

            st.caption(
                f"Size: {uploaded_file.size / 1024:.2f} KB"
            )

            if st.button(
                "Process Document",
                use_container_width=True,
                disabled=not backend_ready
            ):

                try:

                    content = uploaded_file.getvalue()

                    with st.spinner(
                        "Processing document..."
                    ):

                        process_pdf(
                            uploaded_file.name,
                            content
                        )

                        save_document(
                            chat_id,
                            uploaded_file.name,
                            content
                        )

                    st.session_state.indexed_chat_id = (
                        chat_id
                    )

                    st.rerun()

                except Exception as error:

                    st.error(str(error))

    if st.session_state.indexed_chat_id == chat_id:

        st.success("Document Ready")

    else:

        st.info("Activate a document to ask questions.")

    st.divider()

    # Previous conversations
    st.subheader("Chat History")

    conversations = get_conversations()

    for chat in conversations:

        col1, col2 = st.columns([5, 1])

        with col1:

            if st.button(
                chat["title"],
                key=f"open_{chat['id']}",
                use_container_width=True,
                type=(
                    "primary"
                    if chat["id"] == chat_id
                    else "secondary"
                )
            ):

                if chat["id"] != chat_id:

                    st.session_state.chat_id = (
                        chat["id"]
                    )

                    st.session_state.indexed_chat_id = None

                    st.rerun()

        with col2:

            if st.button(
                "🗑",
                key=f"delete_{chat['id']}",
                help="Delete conversation permanently"
            ):

                delete_conversation(chat["id"])

                if chat["id"] == chat_id:

                    remaining = get_conversations()

                    st.session_state.chat_id = (
                        remaining[0]["id"]
                        if remaining
                        else create_conversation()
                    )

                    st.session_state.indexed_chat_id = None

                st.rerun()

    st.divider()

    st.caption(
        "Powered by RAG, Groq and ChromaDB"
    )

    st.caption(
        "Chat history stored using SQLite"
    )

# Main application
st.title("AI Document Intelligence")

st.caption(
    "Enterprise Knowledge Assistant"
)

st.divider()

st.subheader(conversation["title"])

# Retrieve permanently stored messages
messages = get_messages(chat_id)

# Welcome screen
if not messages:

    st.markdown("### How can I help you today?")

    st.write(
        "Upload a PDF and ask questions "
        "about its contents."
    )

    st.write("**Example questions:**")

    st.write("- Summarize this document.")
    st.write("- Explain the main concepts.")
    st.write("- What are the key findings?")

# Display stored conversation
for message in messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["sources"]:

            with st.expander("View Document Sources"):

                for index, source in enumerate(
                    message["sources"],
                    start=1
                ):

                    st.write(f"Source {index}")

                    st.write(source)

                    st.divider()

# Enable chat only when document is ready
document_ready = (
    backend_ready
    and st.session_state.indexed_chat_id == chat_id
)

# User input
question = st.chat_input(
    "Ask anything about your document...",
    disabled=not document_ready
)

if question and question.strip():

    question = question.strip()

    # Save user question permanently
    save_message(
        chat_id,
        "user",
        question
    )

    # Automatically create conversation title
    if conversation["title"] == "New Chat":

        title = question[:45]

        if len(question) > 45:
            title += "..."

        update_title(chat_id, title)

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # Prepare recent conversation context
                history = [
                    {
                        "role": msg["role"],
                        "content": msg["content"]
                    }
                    for msg in messages[-10:]
                ]

                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "history": history
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer generated."
                )

                sources = result.get(
                    "sources", []
                )

                # Save AI answer permanently
                save_message(
                    chat_id,
                    "assistant",
                    answer,
                    sources
                )

                st.rerun()

            except requests.exceptions.Timeout:

                st.error(
                    "Answer generation timed out."
                )

            except requests.exceptions.RequestException as error:

                st.error(f"Request failed: {error}")

                if error.response is not None:

                    st.code(error.response.text)