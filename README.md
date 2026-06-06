# Intelligent Document RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Gradio, FAISS, Sentence Transformers, and Gemini. The application allows users to upload PDF documents, process them into searchable chunks, and ask questions grounded in the uploaded content.

## Features

- Upload and analyze PDF documents
- Automatic text extraction
- OCR support for scanned PDFs
- Document chunking for efficient retrieval
- Semantic search using Sentence Transformers
- FAISS vector database for fast retrieval
- Metadata-aware document organization
- Source attribution for answers
- Confidence scoring
- Interactive Gradio web interface
- Multi-document support

## Tech Stack

### Frontend

- Gradio

### Retrieval Pipeline

- PyMuPDF
- PyPDF
- Sentence Transformers
- FAISS

### LLM

- Google Gemini 2.5 Flash

### Utilities

- NumPy
- Pandas
- Pillow
- Tesseract OCR

---

## Project Structure

```text
document-rag-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── test_docs/
│
└── .venv/
```

---

## Installation

### Clone the Repository

```bash
git clone <your-repository-url>
cd document-rag-chatbot
```

### Create a Virtual Environment

#### Mac/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=YOUR_API_KEY
```

Get a Gemini API key from Google AI Studio.

---

## Running the Application

```bash
python3 app.py
```

The application will start locally at:

```text
http://127.0.0.1:7860
```

Open the URL in your browser.

---

## How It Works

1. Upload a PDF document.
2. Extract text from each page.
3. Apply OCR if needed.
4. Split content into chunks.
5. Generate embeddings using Sentence Transformers.
6. Store embeddings in FAISS.
7. Retrieve the most relevant chunks for a user query.
8. Build a context-aware prompt.
9. Generate a grounded response using Gemini.
10. Return the answer along with supporting sources.

---

## Example Questions

### Supplier Quality Report

- What was the supplier's on-time delivery performance?
- What recommendations did management make?
- What risks were reviewed by the risk committee?

### Multi-Section Retrieval

- Summarize the manufacturing and logistics sections.
- What was the supplier's on-time delivery rate and what risks were reviewed by management?

### Hallucination Testing

- What was the supplier's annual revenue?

The chatbot should indicate that the information is not available in the document.

---

## Current Limitations

- Gemini free-tier quotas may limit request volume.
- Large documents may require additional optimization.
- OCR accuracy depends on document quality.
- Retrieval quality depends on chunk size and embedding quality.

---

## Future Improvements

- Local open-source LLM support (Llama, Qwen, Mistral)
- Hybrid keyword + vector search
- Improved metadata filtering
- Persistent vector storage
- Multi-user authentication
- Cloud deployment
- Document collections and folders
