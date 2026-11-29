
import pymupdf
import pytesseract
from PIL import Image
from pathlib import Path
from io import BytesIO

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

def extract_pdf_text(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_text = ""

    for page_number, page in enumerate(document, start=1):

        # First try normal PDF text extraction
        text = page.get_text()

        # If the page has little or no text, use OCR
        if len(text.strip()) < 30:

            print(f"Running OCR on page {page_number}...")

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                alpha=False
            )

            image = Image.open(
                BytesIO(pix.tobytes("png"))
            )

            text = pytesseract.image_to_string(
                image,
                lang="eng"
            )

        if text.strip():

            extracted_text += (
                f"\n--- Page {page_number} ---\n"
            )

            extracted_text += text

    document.close()

    return extracted_text

if __name__ == "__main__":

    pdf_path = "data/uploads/sample.pdf"

    try:

        text = extract_pdf_text(pdf_path)

        if text.strip():

            print("PDF text extracted successfully!")

            output_path = Path(
                "data/processed/extracted_text.txt"
            )

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path.write_text(
                text,
                encoding="utf-8"
            )

            print("Extracted text saved successfully!")
            print("Output file:", output_path)

        else:

            print("No readable text found in this PDF.")

    except FileNotFoundError:

        print("Error: PDF file not found.")

    except Exception as e:

        print("Error while processing PDF:", e)