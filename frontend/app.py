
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


# Backend API URL
API_URL = "http://127.0.0.1:8000"


# Page configuration
st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize SQLite database
initialize_database()


# Initialize session state
defaults = {
    "chat_id": None,
    "indexed_chat_id": None,
    "document_id": None,
    "processing_time": 0,
    "cached_document": False,
    "last_response_time": 0,
    "last_response_chat_id": None
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# Initialize active conversation
if st.session_state.chat_id is None:

    conversations = get_conversations()

    if conversations:

        st.session_state.chat_id = (
            conversations[0]["id"]
        )

    else:

        st.session_state.chat_id = (
            create_conversation()
        )


# Reset document session
def reset_document_state():

    st.session_state.indexed_chat_id = None

    st.session_state.document_id = None

    st.session_state.processing_time = 0

    st.session_state.cached_document = False


# Get active conversation
chat_id = st.session_state.chat_id

conversation = get_conversation(chat_id)


# Handle missing conversation
if conversation is None:

    st.session_state.chat_id = (
        create_conversation()
    )

    reset_document_state()

    st.rerun()


# Cache backend health check
@st.cache_data(ttl=10, show_spinner=False)
def check_backend():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except requests.exceptions.RequestException:

        return False


backend_ready = check_backend()


# Process PDF using optimized backend
def process_pdf(filename, content):

    reset_document_state()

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

    result = response.json()

    st.session_state.document_id = (
        result["document_id"]
    )

    st.session_state.processing_time = (
        result.get("processing_time", 0)
    )

    st.session_state.cached_document = (
        result.get("cached", False)
    )

    return result


# Display document sources
def display_sources(sources):

    if sources:

        with st.expander(
            "📖 View Document Sources"
        ):

            for index, source in enumerate(
                sources, start=1
            ):

                if isinstance(source, dict):

                    page = source.get(
                        "page", "N/A"
                    )

                    st.markdown(
                        f"**Source {index} | Page {page}**"
                    )

                    st.write(
                        source.get(
                            "text",
                            source
                        )
                    )

                    if "distance" in source:

                        st.caption(
                            "Vector distance: "
                            f"{source['distance']}"
                        )

                else:

                    st.write(
                        f"Source {index}"
                    )

                    st.write(source)

                st.divider()


# Display API errors
def display_error(error):

    st.error(str(error))

    if (
        isinstance(
            error,
            requests.exceptions.RequestException
        )
        and error.response is not None
    ):

        st.code(error.response.text)


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.title("📚 AI Assistant")

    st.caption(
        "Enterprise Knowledge Workspace"
    )

    if backend_ready:

        st.success("Backend Connected")

    else:

        st.error("Backend Disconnected")

        if st.button("Retry Connection"):

            check_backend.clear()

            st.rerun()


    # New conversation
    if st.button(
        "＋ New Chat",
        type="primary",
        use_container_width=True
    ):

        st.session_state.chat_id = (
            create_conversation()
        )

        reset_document_state()

        st.rerun()


    st.divider()

    st.subheader("📁 Document Workspace")


    # Existing saved document
    if conversation["document_name"]:

        st.markdown(
            "**Current Document**"
        )

        st.write(
            "📄 " + conversation["document_name"]
        )

        st.caption(
            "Document saved permanently"
        )


        # Activate previous document
        if (
            st.session_state.indexed_chat_id
            != chat_id
        ):

            if st.button(
                "Activate Saved Document",
                use_container_width=True,
                disabled=not backend_ready
            ):

                try:

                    path = Path(
                        conversation["document_path"]
                    )

                    if not path.exists():

                        raise FileNotFoundError(
                            "Saved PDF was not found."
                        )

                    with st.spinner(
                        "Restoring document..."
                    ):

                        process_pdf(
                            conversation["document_name"],
                            path.read_bytes()
                        )

                    st.session_state.indexed_chat_id = (
                        chat_id
                    )

                    st.rerun()

                except Exception as error:

                    display_error(error)


    # Upload new document
    else:

        uploaded_file = st.file_uploader(
            "Upload PDF document",
            type=["pdf"],
            key=f"upload_{chat_id}"
        )

        if uploaded_file is not None:

            st.write(
                "**File:**",
                uploaded_file.name
            )

            st.caption(
                f"Size: "
                f"{uploaded_file.size / 1024:.2f} KB"
            )

            if st.button(
                "Process Document",
                type="primary",
                use_container_width=True,
                disabled=not backend_ready
            ):

                try:

                    content = (
                        uploaded_file.getvalue()
                    )

                    with st.spinner(
                        "Extracting and indexing PDF..."
                    ):

                        result = process_pdf(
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

                    display_error(error)


    # Document readiness
    document_ready = (
        backend_ready
        and st.session_state.indexed_chat_id == chat_id
        and st.session_state.document_id is not None
    )


    # Performance metrics
    if document_ready:

        st.success("Document Ready")

        st.metric(
            "PDF Processing Time",
            f"{st.session_state.processing_time:.3f} s"
        )

        if st.session_state.cached_document:

            st.success(
                "⚡ Cached document reused"
            )

            st.caption(
                "Existing embeddings loaded. "
                "No repeated indexing required."
            )

        else:

            st.caption(
                "New document indexed successfully."
            )

    else:

        st.info(
            "Upload or activate a document."
        )


    st.divider()


    # Permanent conversation history
    st.subheader("💬 Chat History")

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

                    reset_document_state()

                    st.rerun()


        with col2:

            if st.button(
                "🗑",
                key=f"delete_{chat['id']}",
                help="Delete conversation"
            ):

                st.session_state.pending_delete = (
                    chat["id"]
                )


    # Confirm deletion
    if st.session_state.get("pending_delete"):

        delete_id = (
            st.session_state.pending_delete
        )

        st.warning(
            "Delete this conversation permanently?"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Confirm",
                key="confirm_delete"
            ):

                delete_conversation(delete_id)

                st.session_state.pending_delete = None

                if delete_id == chat_id:

                    remaining = get_conversations()

                    st.session_state.chat_id = (
                        remaining[0]["id"]
                        if remaining
                        else create_conversation()
                    )

                    reset_document_state()

                st.rerun()

        with col2:

            if st.button(
                "Cancel",
                key="cancel_delete"
            ):

                st.session_state.pending_delete = None

                st.rerun()


    st.divider()

    st.caption("Technology Stack")

    st.write(
        "Python · FastAPI · Streamlit · "
        "SQLite · ChromaDB · Groq"
    )

    st.caption(
        "Version 3.0 | Optimized RAG"
    )


# ==============================
# MAIN CHAT INTERFACE
# ==============================

st.title("📚 AI Document Intelligence")

st.caption(
    "Enterprise Knowledge Assistant | "
    "Powered by Conversational RAG"
)

st.divider()


# Conversation title
st.subheader(conversation["title"])


# Display response time
if (
    st.session_state.last_response_chat_id
    == chat_id
):

    st.caption(
        "⚡ Last response generated in "
        f"{st.session_state.last_response_time:.3f} seconds"
    )


# Load permanent chat history
messages = get_messages(chat_id)


# Welcome screen
if not messages:

    st.markdown(
        "### How can I help you today?"
    )

    st.write(
        "Upload your document and start "
        "asking questions."
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("**📄 Document Summary**")

            st.caption(
                "Summarize the uploaded document."
            )

        with st.container(border=True):

            st.markdown("**🔍 Find Information**")

            st.caption(
                "Search specific document details."
            )

    with col2:

        with st.container(border=True):

            st.markdown("**💡 Explain Concepts**")

            st.caption(
                "Understand difficult topics."
            )

        with st.container(border=True):

            st.markdown("**📖 Source References**")

            st.caption(
                "View relevant document pages."
            )


# Display previous conversations
for message in messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        display_sources(
            message.get("sources", [])
        )

        if message.get("created_at"):

            st.caption(
                message["created_at"] + " UTC"
            )


# Document availability
if not document_ready:

    st.info(
        "Upload or activate your PDF from "
        "the sidebar to start chatting."
    )


# Chat input
question = st.chat_input(
    "Ask anything about your document...",
    disabled=not document_ready
)


# Process user question
if question and question.strip():

    question = question.strip()


    # Store user question permanently
    save_message(
        chat_id,
        "user",
        question
    )


    # Generate conversation title
    if conversation["title"] == "New Chat":

        title = question[:45]

        if len(question) > 45:

            title += "..."

        update_title(
            chat_id,
            title
        )


    # Display user question
    with st.chat_message("user"):

        st.markdown(question)


    # Generate AI answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching document and generating answer..."
        ):

            try:

                # Retrieve recent chat context
                history = [
                    {
                        "role": message["role"],
                        "content": message["content"]
                    }
                    for message in messages[-6:]
                ]


                # Send question to optimized backend
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "document_id": (
                            st.session_state.document_id
                        ),
                        "history": history
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()


                # Extract generated answer
                answer = result.get(
                    "answer",
                    "No answer generated."
                )

                sources = result.get(
                    "sources",
                    []
                )


                # Store performance metrics
                st.session_state.last_response_time = (
                    result.get("response_time", 0)
                )

                st.session_state.last_response_chat_id = (
                    chat_id
                )


                # Save answer permanently
                save_message(
                    chat_id,
                    "assistant",
                    answer,
                    sources
                )

                st.rerun()


            except requests.exceptions.Timeout:

                st.error(
                    "Answer generation timed out. "
                    "Please try again."
                )

            except Exception as error:

                display_error(error)
