
import streamlit as st
import requests

from pathlib import Path

from auth_ui import (
    show_authentication_page,
    validate_session,
    get_auth_headers,
    logout_user
)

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

API_URL = "http://127.0.0.1:8000"

MAX_FILE_SIZE = 20 * 1024 * 1024

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ----------------------------------------
# Authentication
# ----------------------------------------

if not validate_session():

    show_authentication_page()

    st.stop()

user_id = st.session_state["user_id"]

user_name = st.session_state["user_name"]

initialize_database()


# ----------------------------------------
# Session State
# ----------------------------------------

defaults = {
    "chat_id": None,
    "document_id": None,
    "indexed_chat_id": None,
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
    st.session_state.indexed_chat_id = None
    st.session_state.processing_time = 0
    st.session_state.response_time = 0
    st.session_state.total_chunks = 0
    st.session_state.cached = False
    st.session_state.mode = None


if st.session_state.chat_id is None:

    conversations = get_conversations(user_id)

    st.session_state.chat_id = (
        conversations[0]["id"]
        if conversations
        else create_conversation(user_id)
    )

chat_id = st.session_state.chat_id

conversation = get_conversation(
    chat_id,
    user_id
)

if conversation is None:

    st.session_state.chat_id = (
        create_conversation(user_id)
    )

    reset_document_state()

    st.rerun()

messages = get_messages(chat_id, user_id)


# ----------------------------------------
# API Error Handling
# ----------------------------------------

def handle_error(error):

    if isinstance(
        error,
        requests.exceptions.HTTPError
    ):

        response = error.response

        if response is not None:

            if response.status_code == 401:

                st.session_state.clear()

                st.rerun()

            if response.status_code == 403:

                st.error("Document access denied.")

                return

            try:

                detail = response.json().get(
                    "detail",
                    "Request failed."
                )

            except ValueError:

                detail = "Request failed."

            st.error(str(detail))

            return

    if isinstance(
        error,
        requests.exceptions.Timeout
    ):

        st.error(
            "Request timed out. Please try again."
        )

    elif isinstance(
        error,
        requests.exceptions.ConnectionError
    ):

        st.error(
            "Backend connection failed."
        )

    else:

        st.error(
            "Unable to complete the request."
        )


# ----------------------------------------
# Process PDF
# ----------------------------------------

def process_pdf(filename, content):

    reset_document_state()

    response = requests.post(
        f"{API_URL}/upload",

        headers=get_auth_headers(),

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

    st.session_state.total_chunks = (
        result.get("total_chunks_stored", 0)
    )

    st.session_state.cached = (
        result.get("cached", False)
    )

    return result


# ----------------------------------------
# Display Retrieved Sources
# ----------------------------------------

def display_sources(sources):

    if sources:

        with st.expander(
            f"📖 Retrieved Sources ({len(sources)})"
        ):

            for index, source in enumerate(
                sources, 1
            ):

                if isinstance(source, dict):

                    st.markdown(
                        f"**Source {index} | "
                        f"Page {source.get('page', 'N/A')}**"
                    )

                    st.write(
                        source.get("text", "")
                    )

                else:

                    st.write(source)

                st.divider()


# ----------------------------------------
# Sidebar
# ----------------------------------------

with st.sidebar:

    st.title("📚 Knowledge AI")

    st.success("Authenticated Session")

    st.markdown(f"**Welcome, {user_name}**")

    st.caption(
        st.session_state["user_email"]
    )

    if st.button(
        "Logout",
        use_container_width=True
    ):

        logout_user()

    st.divider()

    if st.button(
        "＋ New Chat",
        type="primary",
        use_container_width=True
    ):

        st.session_state.chat_id = (
            create_conversation(user_id)
        )

        st.session_state.delete_id = None

        reset_document_state()

        st.rerun()

    st.subheader("Document Workspace")

    # Existing Document

    if conversation.get("document_name"):

        st.write(
            "📄 " + conversation["document_name"]
        )

        document_path = Path(
            conversation["document_path"]
        )

        if document_path.exists():

            pdf_bytes = document_path.read_bytes()

            try:

                info = get_pdf_information(
                    pdf_bytes
                )

                st.caption(
                    f"{info['pages']} pages | "
                    f"{info['size_kb']} KB"
                )

            except Exception:

                st.caption(
                    "PDF information unavailable."
                )

            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name=conversation["document_name"],
                mime="application/pdf",
                use_container_width=True
            )

            if (
                st.session_state.indexed_chat_id
                != chat_id

                or not st.session_state.document_id
            ):

                if st.button(
                    "Activate Saved Document",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Restoring document..."
                        ):

                            process_pdf(
                                conversation["document_name"],
                                pdf_bytes
                            )

                        st.session_state.indexed_chat_id = (
                            chat_id
                        )

                        st.rerun()

                    except Exception as error:

                        handle_error(error)

        else:

            st.warning("Saved PDF is missing.")

    # Upload New Document

    else:

        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            key=f"upload_{chat_id}"
        )

        if uploaded_file is not None:

            if uploaded_file.size > MAX_FILE_SIZE:

                st.error(
                    "Maximum file size is 20 MB."
                )

            elif st.button(
                "Process Document",
                type="primary",
                use_container_width=True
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
                            content,
                            user_id
                        )

                    st.session_state.indexed_chat_id = (
                        chat_id
                    )

                    st.rerun()

                except Exception as error:

                    handle_error(error)

    document_ready = (
        st.session_state.indexed_chat_id == chat_id
        and st.session_state.document_id is not None
    )

    if document_ready:

        st.success("Document Ready")

        if st.session_state.cached:

            st.caption("Cached embeddings reused")

    else:

        st.info("Upload or activate a PDF.")

    show_preview = st.checkbox(
        "Show PDF Preview",
        disabled=not bool(
            conversation.get("document_name")
        ),
        key=f"preview_{chat_id}"
    )

    st.divider()

    # User-specific Chat History

    st.subheader("My Conversations")

    for chat in get_conversations(user_id):

        col1, col2 = st.columns([5, 1])

        with col1:

            if st.button(
                chat["title"],
                key=f"open_{chat['id']}",
                use_container_width=True
            ):

                if chat["id"] != chat_id:

                    st.session_state.chat_id = (
                        chat["id"]
                    )

                    st.session_state.delete_id = None

                    reset_document_state()

                    st.rerun()

        with col2:

            if st.button(
                "🗑",
                key=f"delete_{chat['id']}"
            ):

                st.session_state.delete_id = (
                    chat["id"]
                )

    if st.session_state.delete_id:

        st.warning("Delete this conversation?")

        col1, col2 = st.columns(2)

        with col1:

            if st.button("Confirm"):

                delete_id = (
                    st.session_state.delete_id
                )

                delete_conversation(
                    delete_id,
                    user_id
                )

                st.session_state.delete_id = None

                if delete_id == chat_id:

                    remaining = get_conversations(
                        user_id
                    )

                    st.session_state.chat_id = (
                        remaining[0]["id"]
                        if remaining
                        else create_conversation(user_id)
                    )

                    reset_document_state()

                st.rerun()

        with col2:

            if st.button("Cancel"):

                st.session_state.delete_id = None

                st.rerun()

    st.divider()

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

    st.caption(
        "Python · FastAPI · Streamlit · "
        "ChromaDB · Groq · SQLite"
    )

    st.caption("Version 6.0 | Secure RAG")


# ----------------------------------------
# Main Dashboard
# ----------------------------------------

st.title("AI Document Intelligence")

st.caption(
    "Enterprise Knowledge Assistant | "
    "Secure Conversational RAG"
)

st.divider()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Document Status",
    "Ready" if document_ready else "Pending"
)

col2.metric(
    "Indexed Chunks",
    st.session_state.total_chunks
)

col3.metric(
    "Processing Time",
    f"{st.session_state.processing_time:.2f} s"
)

col4.metric(
    "Response Time",
    f"{st.session_state.response_time:.2f} s"
)

if st.session_state.mode:

    st.caption(
        f"Last Mode: {st.session_state.mode}"
    )

st.divider()


# ----------------------------------------
# PDF Preview
# ----------------------------------------

if show_preview and conversation.get(
    "document_path"
):

    chat_column, preview_column = st.columns(
        [3, 2]
    )

    with preview_column:

        st.subheader("PDF Preview")

        try:

            display_pdf_preview(
                conversation["document_path"],
                chat_id
            )

        except Exception:

            st.error("Unable to preview PDF.")

else:

    chat_column = st.container()


# ----------------------------------------
# Chat Interface
# ----------------------------------------

with chat_column:

    st.subheader(conversation["title"])

    if not messages:

        st.markdown(
            "### Explore your documents with AI"
        )

        st.write(
            "Upload a PDF, generate summaries "
            "and ask document-related questions."
        )

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            display_sources(
                message.get("sources", [])
            )

    quick_question = None

    # Summary Actions

    if document_ready:

        st.markdown("### Document Analysis")

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("#### ⚡ Short Summary")

                st.caption(
                    "Quick overview and important points."
                )

                if st.button(
                    "Generate Short Summary",
                    type="primary",
                    use_container_width=True
                ):

                    quick_question = (
                        "Generate a short summary "
                        "of the document."
                    )

        with col2:

            with st.container(border=True):

                st.markdown("#### 📑 Detailed Summary")

                st.caption(
                    "Comprehensive document analysis."
                )

                if st.button(
                    "Generate Detailed Summary",
                    use_container_width=True
                ):

                    quick_question = (
                        "Generate a detailed summary "
                        "of the entire document."
                    )

    else:

        st.info(
            "Upload or activate a PDF to start."
        )

    typed_question = st.chat_input(
        "Ask anything about your document...",
        disabled=not document_ready
    )

    question = typed_question or quick_question

    # Protected Question Answering

    if document_ready and question and question.strip():

        question = question.strip()

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Analyzing document..."
                ):

                    history = [
                        {
                            "role": message["role"],
                            "content": message["content"]
                        }
                        for message in messages[-6:]
                    ]

                    response = requests.post(
                        f"{API_URL}/ask",

                        headers=get_auth_headers(),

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

                    sources = result.get(
                        "sources",
                        []
                    )

                    save_message(
                        chat_id,
                        "user",
                        question,
                        user_id
                    )

                    save_message(
                        chat_id,
                        "assistant",
                        answer,
                        user_id,
                        sources
                    )

                    if conversation["title"] == "New Chat":

                        title = question[:45]

                        if len(question) > 45:

                            title += "..."

                        update_title(
                            chat_id,
                            title,
                            user_id
                        )

                    st.session_state.response_time = (
                        result.get("response_time", 0)
                    )

                    st.session_state.mode = (
                        result.get("mode", "Enhanced RAG")
                    )

                st.rerun()

            except Exception as error:

                handle_error(error)

    st.caption(
        "AI-generated answers may contain errors. "
        "Verify important information using "
        "the original document."
    )
