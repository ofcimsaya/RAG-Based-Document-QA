"""Load text from PDF and TXT files uploaded to the app."""

from io import BytesIO
from pypdf import PdfReader


def extract_text(uploaded_file):
    """Return extracted text from an uploaded PDF or TXT file."""
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(uploaded_file.getvalue()))
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_number}]\n{text}")
        return "\n\n".join(pages)

    if filename.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")
