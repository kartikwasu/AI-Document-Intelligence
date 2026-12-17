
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

from utils import (
    display_pdf_preview,
    export_conversation,
    safe_filename,
    get_pdf_information
)

# -----------------------------------------
# Page Configuration
# -----------------------------------------

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"
MAX_FILE_SIZE = 20 * 1024 * 1024

st.title("AI Document Intelligence")
st.caption(
    "Enterprise Knowledge Assistant | Intelligent Document Analysis"
)

# -----------------------------------------
# Initialize Database
# -----------------------------------------

try:
    initialize_database()
except Exception as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()

# -----------------------------------------
# Session State
# -----------------------------------------

defaults = {
    "chat_id": None,
    "document_id": None,
    "active_chat_id": None,
    "processing_time": 0,
    "response_time": 0,
    "total_chunks": 0,
    "cached": False,
    "mode": None,
    "delete_id": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_document_state():

    st.session_state.document_id = None
    st.session_state.active_chat_id = None
    st.session_state.processing_time = 0
    st.session_state.response_time = 0
    st.session_state.total_chunks = 0
    st.session_state.cached = False
    st.session_state.mode = None


# -----------------------------------------
# Load Conversation
# -----------------------------------------

conversations = get_conversations()

if st.session_state.chat_id is None:

    if conversations:
        st.session_state.chat_id = conversations[0]["id"]
    else:
        st.session_state.chat_id = create_conversation()

chat_id = st.session_state.chat_id
conversation = get_conversation(chat_id)

if conversation is None:

    reset_document_state()

    st.session_state.chat_id = create_conversation()

    chat_id = st.session_state.chat_id
    conversation = get_conversation(chat_id)

messages = get_messages(chat_id)

# -----------------------------------------
# Backend Connection
# -----------------------------------------

@st.cache_data(ttl=10, show_spinner=False)
def check_backend():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        return response.status_code == 200

    except requests.exceptions.RequestException:
        return False


backend_ready = check_backend()

# -----------------------------------------
# Error Handling
# -----------------------------------------

def display_error(error):

    if isinstance(error, requests.exceptions.Timeout):

        st.error(
            "The request timed out. "
            "Please try a smaller document or question."
        )
        return

    if isinstance(
        error,
        requests.exceptions.ConnectionError
    ):

        st.error(
            "Cannot connect to FastAPI. "
            "Please check the backend server."
        )
        return

    detail = str(error)

    if isinstance(
        error,
        requests.exceptions.RequestException
    ):

        if error.response is not None:

            try:
                detail = str(
                    error.response.json().get(
                        "detail", detail
                    )
                )

            except ValueError:
                detail = error.response.text

    if (
        "429" in detail
        or "rate_limit" in detail.lower()
        or "rate limit" in detail.lower()
    ):

        st.warning(
            "AI service rate limit reached. "
            "Please wait and try again."
        )

    else:
        st.error("Unable to complete the request.")

    with st.expander("Technical Error Details"):
        st.code(detail)


# -----------------------------------------
# PDF Processing
# -----------------------------------------

def process_document(filename, content):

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

    st.session_state.document_id = result["document_id"]

    st.session_state.processing_time = result.get(
        "processing_time", 0
    )

    st.session_state.total_chunks = result.get(
        "total_chunks_stored", 0
    )

    st.session_state.cached = result.get(
        "cached", False
    )

    return result


# -----------------------------------------
# Display Retrieved Sources
# -----------------------------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Retrieved Sources ({len(sources)})"
    ):

        for index, source in enumerate(sources, 1):

            if isinstance(source, dict):

                page = source.get("page", "N/A")

                st.markdown(
                    f"**Source {index} | Page {page}**"
                )

                st.write(source.get("text", ""))

                if "distance" in source:

                    st.caption(
                        f"Vector distance: {source['distance']}"
                    )

            else:
                st.write(source)

            st.divider()


# -----------------------------------------
# Sidebar
# -----------------------------------------

with st.sidebar:

    st.title("📚 Knowledge AI")

    st.caption("Enterprise Document Workspace")

    if backend_ready:

        st.success("Backend Online")

    else:

        st.error("Backend Offline")

        if st.button("Reconnect Backend"):

            check_backend.clear()
            st.rerun()

    if st.button(
        "＋ New Chat",
        type="primary",
        use_container_width=True
    ):

        st.session_state.chat_id = create_conversation()
        st.session_state.delete_id = None

        reset_document_state()
        st.rerun()

    st.divider()

    # -------------------------------------
    # Document Workspace
    # -------------------------------------

    st.subheader("Document Workspace")

    if conversation.get("document_name"):

        st.markdown("**Current Document**")

        st.write(conversation["document_name"])

        document_path = Path(
            conversation["document_path"]
        )

        if document_path.is_file():

            pdf_bytes = document_path.read_bytes()

            try:

                info = get_pdf_information(pdf_bytes)

                st.caption(
                    f"{info['pages']} pages | "
                    f"{info['size_kb']} KB"
                )

            except Exception:
                st.caption("PDF information unavailable.")

            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name=conversation["document_name"],
                mime="application/pdf",
                use_container_width=True
            )

            if (
                st.session_state.active_chat_id != chat_id
                or not st.session_state.document_id
            ):

                if st.button(
                    "Activate Saved Document",
                    disabled=not backend_ready,
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Restoring document..."
                        ):

                            process_document(
                                conversation["document_name"],
                                pdf_bytes
                            )

                        st.session_state.active_chat_id = chat_id

                        st.rerun()

                    except Exception as error:
                        display_error(error)

        else:
            st.warning("Saved PDF file is missing.")

    else:

        uploaded_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            key=f"upload_{chat_id}"
        )

        st.caption("Maximum file size: 20 MB")

        if uploaded_file is not None:

            if uploaded_file.size > MAX_FILE_SIZE:

                st.error("File exceeds the 20 MB limit.")

            elif st.button(
                "Process Document",
                type="primary",
                disabled=not backend_ready,
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Extracting text and indexing PDF..."
                    ):

                        content = uploaded_file.getvalue()

                        process_document(
                            uploaded_file.name,
                            content
                        )

                        save_document(
                            chat_id,
                            uploaded_file.name,
                            content
                        )

                    st.session_state.active_chat_id = chat_id

                    st.rerun()

                except Exception as error:
                    display_error(error)

    document_ready = (
        backend_ready
        and st.session_state.active_chat_id == chat_id
        and st.session_state.document_id is not None
    )

    if document_ready:

        st.success("Document Ready")

        if st.session_state.cached:
            st.caption("⚡ Cached embeddings reused")

    else:

        st.info("Upload or activate a document.")

    show_preview = st.checkbox(
        "Show PDF Preview",
        disabled=not bool(
            conversation.get("document_path")
        ),
        key=f"preview_{chat_id}"
    )

    st.divider()

    # -------------------------------------
    # Conversation History
    # -------------------------------------

    st.subheader("Recent Conversations")

    for chat in get_conversations():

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

                    st.session_state.chat_id = chat["id"]
                    st.session_state.delete_id = None

                    reset_document_state()
                    st.rerun()

        with col2:

            if st.button(
                "🗑",
                key=f"delete_{chat['id']}"
            ):

                st.session_state.delete_id = chat["id"]

    # Delete Confirmation

    if st.session_state.delete_id:

        st.warning(
            "Delete this conversation and its saved PDF?"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button("Confirm Delete"):

                deleted_id = st.session_state.delete_id

                delete_conversation(deleted_id)

                st.session_state.delete_id = None

                if deleted_id == chat_id:

                    remaining = get_conversations()

                    st.session_state.chat_id = (
                        remaining[0]["id"]
                        if remaining
                        else create_conversation()
                    )

                    reset_document_state()

                st.rerun()

        with col2:

            if st.button("Cancel"):

                st.session_state.delete_id = None
                st.rerun()

    st.divider()

    # Export Conversation

    if messages:

        export_text = export_conversation(
            conversation,
            messages
        )

        st.download_button(
            "Export Conversation",
            data=export_text.encode("utf-8"),
            file_name=(
                safe_filename(conversation["title"])
                + ".txt"
            ),
            mime="text/plain",
            use_container_width=True
        )

    st.divider()

    st.caption("Technology Stack")

    st.write(
        "Python · FastAPI · Streamlit · "
        "ChromaDB · SQLite · Groq"
    )

    st.caption("Version 1.0 | Enhanced RAG")


# -----------------------------------------
# Performance Dashboard
# -----------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Document",
        "Ready" if document_ready else "Pending"
    )

with col2:

    st.metric(
        "Indexed Chunks",
        st.session_state.total_chunks
        if document_ready else "—"
    )

with col3:

    st.metric(
        "Processing Time",
        f"{st.session_state.processing_time:.2f}s"
        if document_ready else "—"
    )

with col4:

    st.metric(
        "Response Time",
        f"{st.session_state.response_time:.2f}s"
        if st.session_state.response_time else "—"
    )

if st.session_state.mode:

    st.caption(
        f"Processing Mode: {st.session_state.mode}"
    )

st.divider()

# -----------------------------------------
# PDF Preview
# -----------------------------------------

if show_preview and conversation.get("document_path"):

    chat_column, preview_column = st.columns([3, 2])

    with preview_column:

        st.subheader("PDF Preview")

        try:

            display_pdf_preview(
                conversation["document_path"],
                chat_id
            )

        except Exception as error:
            display_error(error)

else:

    chat_column = st.container()

# -----------------------------------------
# Main Chat Interface
# -----------------------------------------

with chat_column:

    st.subheader(conversation["title"])

    if not messages:

        st.markdown("### Explore your documents with AI")

        st.write(
            "Upload a document to ask questions, "
            "generate summaries and discover insights."
        )

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("**📄 Document Analysis**")

                st.caption(
                    "Extract information from PDF documents."
                )

            with st.container(border=True):

                st.markdown("**🔍 Semantic Search**")

                st.caption(
                    "Find relevant information using embeddings."
                )

        with col2:

            with st.container(border=True):

                st.markdown("**💬 Conversational AI**")

                st.caption(
                    "Ask questions and follow-up questions."
                )

            with st.container(border=True):

                st.markdown("**📊 Document Summarization**")

                st.caption(
                    "Generate summaries and key findings."
                )

    # Display Previous Messages

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            display_sources(
                message.get("sources", [])
            )

            if message.get("created_at"):

                st.caption(
                    message["created_at"] + " UTC"
                )

    # -------------------------------------
    # Quick Actions
    # -------------------------------------

    # -------------------------------------
    # Document Summary Actions
    # -------------------------------------

    quick_question = None

    if document_ready:

        st.markdown("### Document Analysis")

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown(
                    "#### ⚡ Short Summary"
                )

                st.caption(
                    "Quick overview, main concepts "
                    "and important findings."
                )

                if st.button(
                    "Generate Short Summary",
                    key=f"short_summary_{chat_id}",
                    type="primary",
                    use_container_width=True
                ):

                    quick_question = (
                        "Generate a short summary "
                        "of the document."
                    )

        with col2:

            with st.container(border=True):

                st.markdown(
                    "#### 📑 Detailed Summary"
                )

                st.caption(
                    "Comprehensive analysis, "
                    "section-wise explanation "
                    "and key findings."
                )

                if st.button(
                    "Generate Detailed Summary",
                    key=f"detailed_summary_{chat_id}",
                    use_container_width=True
                ):

                    quick_question = (
                        "Generate a detailed summary "
                        "of the entire document."
                    )

        st.caption(
            "Previously generated summaries "
            "are automatically reused from cache."
        )

    else:

        st.info(
            "Upload or activate a PDF "
            "to start document analysis."
        )

    

   

   
    # -------------------------------------
    # User Question
    # -------------------------------------

    typed_question = st.chat_input(
        "Ask anything about your document...",
        disabled=not document_ready
    )

    question = typed_question or quick_question

    if document_ready and question and question.strip():

        question = question.strip()

        history = [

            {
                "role": message["role"],
                "content": message["content"]
            }

            for message in messages[-6:]
        ]

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Analyzing document and generating answer..."
                ):

                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": question,
                            "document_id": (
                                st.session_state.document_id
                            ),
                            "history": history
                        },
                        timeout=600
                    )

                    response.raise_for_status()

                    result = response.json()

                    answer = result.get(
                        "answer",
                        "No answer generated."
                    )

                    sources = result.get("sources", [])

                    save_message(
                        chat_id,
                        "user",
                        question
                    )

                    save_message(
                        chat_id,
                        "assistant",
                        answer,
                        sources
                    )

                    if conversation["title"] == "New Chat":

                        title = question[:45]

                        if len(question) > 45:
                            title += "..."

                        update_title(chat_id, title)

                    st.session_state.response_time = result.get(
                        "response_time", 0
                    )

                    st.session_state.mode = result.get(
                        "mode", "Question Answering"
                    )

                st.rerun()

            except Exception as error:

                display_error(error)

    st.divider()

    st.caption(
        "AI-generated responses may contain errors. "
        "Verify important information using the original document."
    )
