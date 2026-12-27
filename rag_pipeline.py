"""Core RAG pipeline: chunking, embedding, retrieval and generation."""

import os
import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# A compact, general-purpose sentence embedding model.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping character chunks."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class RAGPipeline:
    """Build a FAISS index and answer questions using retrieved context."""

    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.chunks = []
        self.client = None

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.client = OpenAI(api_key=api_key)

    def build_knowledge_base(self, documents):
        """Create embeddings and a FAISS inner-product similarity index."""
        all_chunks = []
        for document_name, text in documents:
            for chunk in split_into_chunks(text):
                all_chunks.append({
                    "text": chunk,
                    "source": document_name,
                })

        if not all_chunks:
            raise ValueError("No readable text was found in the uploaded files.")

        vectors = self.embedder.encode(
            [item["text"] for item in all_chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = all_chunks
        return len(all_chunks)

    def retrieve(self, question, top_k=4):
        """Return the most semantically similar text chunks."""
        if self.index is None:
            raise ValueError("Build the knowledge base before asking a question.")

        query_vector = self.embedder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        count = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vector, count)

        results = []
        for score, index in zip(scores[0], indices[0]):
            if index >= 0:
                item = dict(self.chunks[int(index)])
                item["score"] = float(score)
                results.append(item)
        return results

    def answer(self, question, top_k=4):
        """Generate an answer grounded in retrieved document context."""
        if self.client is None:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to your .env file and restart the app."
            )

        retrieved = self.retrieve(question, top_k=top_k)
        context_parts = [
            f"Source: {item['source']}\nContent: {item['text']}"
            for item in retrieved
        ]
        context = "\n\n---\n\n".join(context_parts)

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question using only the supplied document "
                        "context. If the context does not contain the answer, clearly "
                        "say that the uploaded documents do not provide enough information. "
                        "Do not invent facts. Mention the source filenames you used."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Document context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )

        return response.choices[0].message.content, retrieved
