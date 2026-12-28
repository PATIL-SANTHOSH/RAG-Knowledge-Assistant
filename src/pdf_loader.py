import re
import time
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

OCR_MODEL = "gemini-3.5-flash-lite"
OCR_BATCH_SIZE = 5  # Send 5 scanned pages per API call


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


def ocr_page_batch(batch: list[tuple[int, bytes]], client: genai.Client) -> dict[int, str]:
    """Transcribe a batch of (page_num, png_bytes) in one Gemini API call."""
    contents = [
        (
            "Transcribe all printed and handwritten text from each page image below. "
            "Preserve headings, bullet points, and code tags (like <a href=...>). "
            "Start each page's transcription with its exact marker like ===PAGE 1===. "
            "If a page is blank, leave it empty after its marker."
        )
    ]

    for page_num, img_bytes in batch:
        contents.append(f"===PAGE {page_num}===")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=OCR_MODEL,
                contents=contents,
            )
            raw_text = response.text or ""
            break
        except errors.ClientError as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(15)
                continue
            raise
    else:
        return {}

    # Split response back into individual pages by ===PAGE X===
    results = {}
    parts = re.split(r"===PAGE\s+(\d+)===", raw_text)
    for i in range(1, len(parts) - 1, 2):
        p_num = int(parts[i])
        p_text = parts[i + 1].strip()
        if p_text:
            results[p_num] = p_text

    return results


def load_and_chunk_pdfs(pdf_files) -> list[dict]:
    """Extract text from digital and scanned/handwritten PDFs and return chunks with metadata."""
    all_chunks = []
    client = None

    for pdf_file in pdf_files:
        if isinstance(pdf_file, str):
            doc = pymupdf.open(pdf_file)
            file_name = pdf_file
        else:
            pdf_file.seek(0)
            doc = pymupdf.open(stream=pdf_file.read(), filetype="pdf")
            file_name = getattr(pdf_file, "name", "uploaded.pdf")

        page_texts = {}
        ocr_queue = []

        # 1. Fast digital extraction first; queue scanned/handwritten pages
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if len(text) >= 20:
                page_texts[page_num] = text
            else:
                pix = page.get_pixmap(dpi=120)
                ocr_queue.append((page_num, pix.tobytes("png")))

        doc.close()

        # 2. Batch-OCR any queued handwritten pages (5 pages per API call)
        if ocr_queue:
            if client is None:
                client = genai.Client()
            for i in range(0, len(ocr_queue), OCR_BATCH_SIZE):
                batch = ocr_queue[i : i + OCR_BATCH_SIZE]
                page_texts.update(ocr_page_batch(batch, client))

        # 3. Chunk all pages in order
        for page_num in sorted(page_texts.keys()):
            for chunk in chunk_text(page_texts[page_num]):
                all_chunks.append(
                    {
                        "text": chunk,
                        "source": file_name,
                        "page": page_num,
                    }
                )

    return all_chunks