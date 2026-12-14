
from pathlib import Path

import pymupdf
import streamlit as st

# ==================================
# PDF INFORMATION
# ==================================

@st.cache_data(show_spinner=False)
def get_pdf_information(pdf_bytes):

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        return {
            "pages": len(document),
            "size_kb": round(
                len(pdf_bytes) / 1024,
                2
            )
        }

# ==================================
# PDF PAGE PREVIEW
# ==================================

@st.cache_data(
    show_spinner=False,
    max_entries=20
)
def render_pdf_page(
    pdf_bytes,
    page_number
):

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        page = document.load_page(
            page_number - 1
        )

        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(1.5, 1.5),
            alpha=False
        )

        return pixmap.tobytes("png")

# ==================================
# DISPLAY PDF PREVIEW
# ==================================

def display_pdf_preview(
    document_path,
    chat_id
):

    path = Path(document_path)

    if not path.exists():

        st.warning(
            "Saved PDF could not be found."
        )

        return

    pdf_bytes = path.read_bytes()

    information = get_pdf_information(
        pdf_bytes
    )

    st.caption(
        f"Pages: {information['pages']} | "
        f"Size: {information['size_kb']} KB"
    )

    page_number = st.number_input(
        "Select Page",
        min_value=1,
        max_value=information["pages"],
        value=1,
        step=1,
        key=f"preview_page_{chat_id}"
    )

    image = render_pdf_page(
        pdf_bytes,
        int(page_number)
    )

    st.image(
        image,
        caption=f"Page {page_number}",
        use_container_width=True
    )

# ==================================
# EXPORT CHAT HISTORY
# ==================================

def export_conversation(
    conversation,
    messages
):

    lines = [
        "AI Document Intelligence",
        "Enterprise Knowledge Assistant",
        "=" * 50,
        "",
        f"Title: {conversation['title']}",
        (
            "Document: "
            f"{conversation.get('document_name') or 'None'}"
        ),
        "",
        "=" * 50,
        ""
    ]

    for message in messages:

        role = (
            "User"
            if message["role"] == "user"
            else "AI Assistant"
        )

        lines.append(role)

        lines.append(
            message.get("content", "")
        )

        sources = message.get(
            "sources", []
        )

        if sources:

            lines.append("")
            lines.append("Retrieved Sources:")

            for source in sources:

                if isinstance(source, dict):

                    lines.append(
                        f"Page {source.get('page', 'N/A')}"
                    )

                    lines.append(
                        source.get("text", "")
                    )

                else:

                    lines.append(str(source))

        lines.append("")
        lines.append("-" * 50)
        lines.append("")

    return "\n".join(lines)

# ==================================
# SAFE EXPORT FILE NAME
# ==================================

def safe_filename(title):

    cleaned = "".join(
        character
        for character in title
        if character.isalnum()
        or character in (" ", "-", "_")
    )

    cleaned = cleaned.strip().replace(
        " ", "_"
    )

    return cleaned[:60] or "conversation"