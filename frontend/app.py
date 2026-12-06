
import streamlit as st
import requests
from datetime import datetime

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind | AI Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. BACKEND CONFIGURATION
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000"

# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_document" not in st.session_state:
    st.session_state.uploaded_document = None

if "document_ready" not in st.session_state:
    st.session_state.document_ready = False

# --------------------------------------------------
# 4. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f5f7fb;
}

/* Main content width and spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #172554;
}

section[data-testid="stSidebar"] * {
    color: #ffffff;
}

/* Sidebar branding */
.brand {
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
}

.brand span {
    color: #91a5ff;
}

.sidebar-caption {
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 30px;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #172554, #394db5);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #e0e7ff;
    font-size: 15px;
}

/* Cards */
.info-card {
    background: white;
    padding: 22px;
    border: 1px solid #e5e9f2;
    border-radius: 15px;
    min-height: 110px;
}

.card-label {
    color: #778198;
    font-size: 13px;
}

.card-value {
    color: #172554;
    font-size: 21px;
    font-weight: 700;
    margin-top: 8px;
}

/* Section headings */
.section-heading {
    color: #172554;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* Small captions */
.muted-text {
    color: #778198;
    font-size: 13px;
}

/* Chat styling */
div[data-testid="stChatMessage"] {
    border-radius: 14px;
}

/* Buttons */
.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background: white;
    border-radius: 12px;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

/* Responsive heading */
@media (max-width: 700px) {
    .hero h1 {
        font-size: 25px;
    }

    .hero {
        padding: 22px;
    }
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 5. HELPER FUNCTIONS
# --------------------------------------------------

def check_backend():
    """Check whether FastAPI is running."""

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except requests.RequestException:
        return False

def upload_document(uploaded_file):
    """Send PDF to FastAPI."""

    try:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf"
            )
        }

        response = requests.post(
            f"{API_URL}/upload",
            files=files,
            timeout=(10, 300)
        )

        if response.status_code == 200:
            return response.json()

        try:
            error_data = response.json()
            error_message = error_data.get(
                "detail",
                "PDF processing failed."
            )
        except ValueError:
            error_message = response.text

        return {"error": error_message}

    except requests.Timeout:
        return {
            "error": "The upload request timed out. Check the backend and try again."
        }

    except requests.RequestException as error:
        return {
            "error": f"Unable to connect to FastAPI: {error}"
        }

def ask_backend(question):
    """Send question to FastAPI RAG endpoint."""

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question},
            timeout=(10, 180)
        )

        if response.status_code == 200:
            return response.json()

        try:
            error_data = response.json()
            error_message = error_data.get(
                "detail",
                "Unable to generate an answer."
            )
        except ValueError:
            error_message = response.text

        return {"error": error_message}

    except requests.Timeout:
        return {
            "error": "The AI response timed out. Please try again."
        }

    except requests.RequestException as error:
        return {
            "error": f"Unable to connect to FastAPI: {error}"
        }

def display_sources(sources):
    """Display source information returned by the API."""

    if not sources:
        return

    with st.expander("📚 View retrieved sources"):
        for index, source in enumerate(sources, start=1):

            if isinstance(source, dict):
                source_name = (
                    source.get("source")
                    or source.get("filename")
                    or source.get("file_name")
                    or f"Document chunk {index}"
                )

                page = source.get("page")

                st.markdown(f"**Source {index}: {source_name}**")

                if page is not None:
                    st.caption(f"Page: {page}")

                content = (
                    source.get("text")
                    or source.get("content")
                    or source.get("page_content")
                )

                if content:
                    st.write(str(content)[:1000])

            else:
                st.write(f"{index}. {str(source)}")

# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand">Docu<span>Mind</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">'
        'AI Document Intelligence Platform'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ⚙️ System Status")

    if check_backend():
        st.success("FastAPI backend connected")
    else:
        st.error("FastAPI backend unavailable")

    st.markdown("### 📄 Document Status")

    if st.session_state.document_ready:
        st.success("Document processed")
        st.caption(st.session_state.uploaded_document)
    else:
        st.info("No processed document")

    st.divider()

    st.markdown("### 🛠️ Technology Stack")

    st.caption("Python · Streamlit · FastAPI")
    st.caption("LangChain · ChromaDB · Groq")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("DocuMind | AI Knowledge Assistant")
    st.caption("Version 1.0")

# --------------------------------------------------
# 7. MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>AI Document Assistant</h1>
    <p>
        Upload your documents, explore their content and get
        intelligent answers powered by Retrieval-Augmented Generation.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 8. DASHBOARD METRICS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    document_status = (
        "Processed" if st.session_state.document_ready
        else "Not uploaded"
    )

    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">DOCUMENT STATUS</div>
        <div class="card-value">{document_status}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    chat_count = len([
        message for message in st.session_state.messages
        if message["role"] == "user"
    ])

    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">QUESTIONS ASKED</div>
        <div class="card-value">{chat_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    backend_status = (
        "Connected" if check_backend()
        else "Disconnected"
    )

    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">BACKEND STATUS</div>
        <div class="card-value">{backend_status}</div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# 9. PDF UPLOAD SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">📄 Upload Your Document</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="muted-text">'
    'Upload a PDF document to begin asking questions about its content.'
    '</p>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"],
    help="Maximum file size: 20 MB"
)

if uploaded_file is not None:

    st.info(
        f"Selected file: {uploaded_file.name} "
        f"({uploaded_file.size / (1024 * 1024):.2f} MB)"
    )

    if uploaded_file.size > 20 * 1024 * 1024:
        st.error("File size must not exceed 20 MB.")

    else:
        if st.button(
            "🚀 Upload and Process Document",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Uploading PDF and processing document... "
                "This may take some time."
            ):

                result = upload_document(uploaded_file)

            if "error" in result:

                st.error(result["error"])

            else:

                st.session_state.document_ready = True
                st.session_state.uploaded_document = (
                    result.get("filename", uploaded_file.name)
                )

                # A new document should start a fresh visible chat.
                st.session_state.messages = []

                st.success("PDF uploaded and processed successfully!")

                col_a, col_b = st.columns(2)

                with col_a:
                    st.metric(
                        "Total Pages",
                        result.get("pages", "N/A")
                    )

                with col_b:
                    st.metric(
                        "Chunks Stored",
                        result.get("total_chunks_stored", "N/A")
                    )

                st.rerun()

# --------------------------------------------------
# 10. CHAT ASSISTANT
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">💬 Ask Your Document</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="muted-text">'
    'Ask questions in natural language and receive answers from your PDF.'
    '</p>',
    unsafe_allow_html=True
)

# Display previous messages.

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            display_sources(message["sources"])

# Chat input.

question = st.chat_input(
    "Ask a question about your uploaded document..."
)

if question:

    if not st.session_state.document_ready:

        st.warning("Please upload and process a PDF document first.")

    else:

        # Display and save user question.

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Get answer from FastAPI.

        with st.chat_message("assistant"):

            with st.spinner("Searching your document and generating answer..."):

                result = ask_backend(question)

            if "error" in result:

                answer = f"Unable to generate an answer: {result['error']}"

                st.error(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            else:

                answer = result.get(
                    "answer",
                    "The backend did not return an answer."
                )

                sources = result.get("sources", [])

                st.markdown(answer)

                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8992a5; font-size:12px;">
        DocuMind | AI Document Intelligence & Enterprise Knowledge Assistant
        <br>
        Powered by FastAPI, ChromaDB and Groq AI
    </div>
    """,
    unsafe_allow_html=True
)