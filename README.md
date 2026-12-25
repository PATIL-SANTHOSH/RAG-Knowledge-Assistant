# 📚 Multi-Document RAG Knowledge Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** web application that allows users to upload multiple digital or handwritten/scanned PDFs and ask questions—returning grounded answers with exact page-level source citations.

🔗 **Live Demo:** [Multi-Document RAG Knowledge Assistant](https://rag-knowledge-assistant-4.streamlit.app/)

---

## ✨ Key Features

- **Multi-Document Q&A:** Upload and query multiple PDF files simultaneously through a clean, stateful chat interface.
- **Hybrid PDF Extraction & Multimodal OCR:** Uses `PyMuPDF` for instant digital text extraction and automatically falls back to **batched Gemini Vision OCR** (5 pages per API call with `429` rate-limit retry handling) for scanned and handwritten notes.
- **Semantic Vector Search:** Splits documents using sliding-window character chunking with overlap, generates embeddings with `gemini-embedding-001`, and performs fast similarity search using `FAISS` (`IndexFlatL2`).
- **Grounded Answers & Verifiable Citations:** Prompts `gemini-3.5-flash-lite` to answer strictly from retrieved context, include inline `(Source: filename, Page X)` citations, and expose raw retrieved chunks inside an expandable **View Retrieved Sources** panel.
- **Session Persistence:** Uses Streamlit `st.session_state` to preserve the FAISS index and chat history across interactions without re-processing documents.

---

## 🧠 How It Works

1. **Upload & Extract (`src/pdf_loader.py`):** Digital pages are extracted instantly via `PyMuPDF`. Pages with minimal selectable text (`< 20` characters) are rendered to PNG images and batch-transcribed (5 pages per request) using Gemini Vision.
2. **Chunk & Embed (`src/rag_engine.py`):** Extracted text is split into overlapping 800-character chunks (150-character overlap) with filename and page metadata, then embedded via `gemini-embedding-001` into `float32` vectors.
3. **Index & Retrieve:** Vectors are indexed in an in-memory `FAISS` `IndexFlatL2` index. Each user query is embedded and matched against the top-6 most semantically relevant chunks.
4. **Grounded Generation (`app.py`):** Retrieved chunks and page headers are passed to `gemini-3.5-flash-lite` to produce a grounded answer with inline citations and an inspectable source dropdown.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **Frontend** | Streamlit |
| **LLM & Vision OCR** | Google Gemini (`gemini-3.5-flash-lite` via `google-genai`) |
| **Embeddings** | Google Gemini (`gemini-embedding-001`) |
| **Vector Database** | FAISS (`faiss-cpu`) |
| **PDF & Image Rendering** | PyMuPDF (`pymupdf`) |
| **Environment Management** | `python-dotenv` |

---

## 📁 Project Structure

```text
RAG-Knowledge-Assistant/
├── app.py                  # Streamlit web UI & session state management
├── src/
│   ├── pdf_loader.py       # Hybrid PyMuPDF extraction + batched Gemini Vision OCR
│   └── rag_engine.py       # Embeddings, FAISS indexing, semantic search & grounded Q&A
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv/, .env, and cache files
└── README.md               # Project documentation
```

---

## 🚀 Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/PATIL-SANTHOSH/RAG-Knowledge-Assistant.git](https://github.com/PATIL-SANTHOSH/RAG-Knowledge-Assistant.git)
cd RAG-Knowledge-Assistant
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your API Key
Create a `.env` file in the root directory and add your Google Gemini API key (available from [Google AI Studio](https://aistudio.google.com/)):
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

### 5. Launch the App
```bash
python -m streamlit run app.py
```

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` and `venv/` are listed in `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, and select your repository, `main` branch, and `app.py`.
3. Open **Advanced settings** → **Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   ```
4. Click **Save** and **Deploy**.

---

## 🔮 Future Improvements

- Add a sidebar progress bar for multi-page handwritten OCR jobs.
- Support additional document formats (`.docx`, `.txt`, `.pptx`).
- Persist FAISS indices to disk or a managed vector database for returning users.
- Add hybrid keyword + semantic search (BM25 + FAISS) for exact-term queries.