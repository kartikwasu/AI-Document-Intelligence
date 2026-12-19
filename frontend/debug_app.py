import streamlit as st

st.set_page_config(
    page_title="Frontend Diagnostic",
    layout="wide"
)

st.title("Frontend Diagnostic Test")

st.success("Step 1: Streamlit working")
print("Step 1: Streamlit working", flush=True)

import requests

st.success("Step 2: Requests imported")
print("Step 2: Requests imported", flush=True)

import pymupdf

st.success("Step 3: PyMuPDF imported")
print("Step 3: PyMuPDF imported", flush=True)

from database import (
    initialize_database,
    get_conversations
)

st.success("Step 4: Database imported")
print("Step 4: Database imported", flush=True)

from utils import (
    display_pdf_preview,
    export_conversation,
    safe_filename,
    get_pdf_information
)

st.success("Step 5: Utilities imported")
print("Step 5: Utilities imported", flush=True)

initialize_database()

st.success("Step 6: Database initialized")
print("Step 6: Database initialized", flush=True)

conversations = get_conversations()

st.success("Step 7: Conversations loaded")
print("Step 7: Conversations loaded", flush=True)

st.write("Total conversations:", len(conversations))

try:
    response = requests.get(
        "http://127.0.0.1:8000/health",
        timeout=5
    )

    st.write("Backend status:", response.status_code)

    if response.status_code == 200:
        st.success("Step 8: Backend connected")
        print("Step 8: Backend connected", flush=True)

except Exception as error:
    st.error(str(error))
    print(error, flush=True)

st.success("All diagnostic steps completed!")