import fitz  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

OCR_MODEL = "gemini-3.5-flash-lite"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def extract_text_with_ocr(page: fitz.Page, client: genai.Client) -> str:
    """Render a scanned/handwritten PDF page as an image and transcribe it with Gemini."""
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")

    response = client.models.generate_content(
        model=OCR_MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            (
                "Transcribe all printed and handwritten text from this page accurately. "
                "Preserve headings, bullet points, and code tags (like <a href=...>). "
                "If the page is completely blank, return an empty string."
            ),
        ],
    )
    return (response.text or "").strip()


def load_and_chunk_pdfs(pdf_files) -> list[dict]:
    """Extract text from digital and scanned/handwritten PDFs and return chunks with metadata."""
    all_chunks = []
    client = None  # Only initialized if a scanned/handwritten page is found

    for pdf_file in pdf_files:
        if isinstance(pdf_file, str):
            doc = fitz.open(pdf_file)
            file_name = pdf_file
        else:
            pdf_file.seek(0)
            doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
            file_name = getattr(pdf_file, "name", "uploaded.pdf")

        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text().strip()

            # Fallback to Gemini Vision OCR if the page has little/no digital text
            if len(page_text) < 20:
                if client is None:
                    client = genai.Client()
                page_text = extract_text_with_ocr(page, client)

            if not page_text:
                continue

            for chunk in chunk_text(page_text):
                all_chunks.append(
                    {
                        "text": chunk,
                        "source": file_name,
                        "page": page_num,
                    }
                )

        doc.close()

    return all_chunks
