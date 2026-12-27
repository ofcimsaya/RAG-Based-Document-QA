# RAG-Based-Document-QA

A beginner-friendly **Retrieval-Augmented Generation (RAG)** application that lets users upload PDF or TXT documents and ask questions about their contents.

## What this project demonstrates

- Why large language models (LLMs) can hallucinate.
- Document loading and text extraction.
- Text chunking with overlap.
- Embeddings and semantic similarity.
- Vector search using FAISS.
- Retrieval-Augmented Generation: providing retrieved document context to an LLM.
- A simple document question-answering interface.

## Pipeline

```text
PDF / TXT
   ↓
Text extraction
   ↓
Chunking
   ↓
Embeddings
   ↓
FAISS vector index
   ↓
Retrieve relevant chunks
   ↓
LLM receives question + context
   ↓
Answer with source references
```

## Tech stack

- Python
- Streamlit
- Sentence Transformers (embeddings)
- FAISS (vector search)
- OpenAI API (answer generation)
- pypdf (PDF extraction)

## Run locally

1. Install Python 3.10 or newer.
2. Clone this repository:
   ```bash
   git clone https://github.com/ofcimsaya/RAG-Based-Document-QA.git
   cd RAG-Based-Document-QA
   ```
3. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   ```
   Windows:
   ```bash
   .venv\Scripts\activate
   ```
   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Create a file named `.env` in the project folder and add your own API key:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```
   Keep this key private. Never commit your `.env` file.
6. Start the app:
   ```bash
   streamlit run app.py
   ```

## How to use

1. Open the local Streamlit URL shown in your terminal.
2. Upload one or more PDF or TXT files.
3. Click **Build knowledge base**.
4. Type a question that can be answered from the uploaded documents.
5. Review the answer and the retrieved source chunks.

## Project structure

```text
RAG-Based-Document-QA/
├── app.py                 # Streamlit user interface
├── rag_pipeline.py        # Chunking, embeddings, retrieval and LLM response
├── document_processor.py  # PDF/TXT text extraction
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment variable
├── .gitignore             # Files excluded from Git
└── README.md
```

## Important note

This is an educational prototype. The quality of answers depends on the uploaded documents, retrieval settings and language model. If the documents do not contain the answer, the app is instructed to say so rather than invent information.

## Learning outcomes

After exploring this project, a learner should be able to explain the difference between a normal LLM response and a RAG response, describe how embeddings and vector search work, and identify each stage of a document-based Q&A pipeline.
