
import streamlit as st
import requests

# Backend API URL
API_URL = "http://127.0.0.1:8000"

# Page configuration
st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_ready" not in st.session_state:
    st.session_state.document_ready = False

if "document_name" not in st.session_state:
    st.session_state.document_name = None

# Main heading
st.title("📚 AI Document Intelligence")

st.caption(
    "Enterprise Knowledge Assistant | "
    "Powered by RAG and Generative AI"
)

st.divider()

# Sidebar
with st.sidebar:

    st.header("Document Workspace")

    # Check backend status
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if response.status_code == 200:
            st.success("Backend Connected")
        else:
            st.error("Backend Unavailable")

    except requests.exceptions.RequestException:
        st.error("Backend Not Connected")

    st.divider()

    # PDF upload
    uploaded_file = st.file_uploader(
        "Upload your PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.write("**File:**", uploaded_file.name)

        st.write(
            "**Size:**",
            round(uploaded_file.size / 1024, 2),
            "KB"
        )

        if st.button(
            "Process Document",
            type="primary",
            use_container_width=True
        ):

            st.session_state.document_ready = False

            with st.spinner(
                "Extracting text and generating embeddings..."
            ):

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
                        timeout=600
                    )

                    if response.status_code == 200:

                        result = response.json()

                        st.session_state.document_ready = True

                        st.session_state.document_name = (
                            uploaded_file.name
                        )

                        st.session_state.messages = []

                        st.success(
                            "Document processed successfully!"
                        )

                        st.metric(
                            "Total Pages",
                            result.get("pages", "N/A")
                        )

                        st.metric(
                            "Stored Chunks",
                            result.get(
                                "total_chunks_stored",
                                "N/A"
                            )
                        )

                    else:
                        st.error("PDF processing failed.")
                        st.code(response.text)

                except requests.exceptions.Timeout:
                    st.error(
                        "Processing timed out. "
                        "Check the backend before retrying."
                    )

                except requests.exceptions.RequestException as e:
                    st.error(f"Connection error: {e}")

    st.divider()

    if st.session_state.document_ready:

        st.success("Document Ready")

        st.write(
            st.session_state.document_name
        )

    else:
        st.info("Upload and process a PDF to begin.")

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Technology Stack")

    st.write(
        "Python · FastAPI · Streamlit · "
        "ChromaDB · LangChain · Groq"
    )

# Main chat section
st.subheader("💬 Document Assistant")

if not st.session_state.document_ready:

    st.info(
        "Upload and process a PDF using the sidebar "
        "to start asking questions."
    )

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View Document Sources"):

                for index, source in enumerate(
                    message["sources"], start=1
                ):

                    st.write(f"Source {index}")
                    st.write(source)
                    st.divider()

# User question
question = st.chat_input(
    "Ask a question about your document...",
    disabled=not st.session_state.document_ready
)

if question and question.strip():

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching document and generating answer..."):

            try:

                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=120
                )

                if response.status_code == 200:

                    result = response.json()

                    answer = result.get(
                        "answer",
                        "No answer generated."
                    )

                    sources = result.get("sources", [])

                    st.markdown(answer)

                    if sources:

                        with st.expander("View Document Sources"):

                            for index, source in enumerate(
                                sources, start=1
                            ):

                                st.write(f"Source {index}")
                                st.write(source)
                                st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                else:
                    st.error("Unable to generate answer.")
                    st.code(response.text)

            except requests.exceptions.Timeout:
                st.error("Answer generation timed out.")

            except requests.exceptions.RequestException as e:
                st.error(f"Connection error: {e}")
