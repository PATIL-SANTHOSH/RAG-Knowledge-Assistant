import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()


class RAGEngine:
    def __init__(self):
        self.client = genai.Client()
        self.embedding_model = "gemini-embedding-001"
        self.chat_model = "gemini-3.5-flash-lite"
        self.index = None
        self.chunks = []

    def get_embeddings(self, texts: list[str]) -> np.ndarray:
        """Convert a list of text strings into float32 embedding vectors."""
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        vectors = [emb.values for emb in response.embeddings]
        return np.array(vectors, dtype="float32")

    def build_index(self, chunks: list[dict]) -> None:
        """Embed all document chunks and store them in a FAISS index."""
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.get_embeddings(texts)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 6) -> list[dict]:
        """Find the top_k most relevant chunks for a user question."""
        if self.index is None or not self.chunks:
            return []

        query_vector = self.get_embeddings([query])
        k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(query_vector, k)

        return [self.chunks[i] for i in indices[0]]

    def answer_question(self, query: str, top_k: int = 6) -> tuple[str, list[dict]]:
        """Retrieve relevant chunks and generate a grounded answer with citations."""
        retrieved_chunks = self.search(query, top_k=top_k)

        context_blocks = []
        for chunk in retrieved_chunks:
            header = f"[Source: {chunk['source']}, Page {chunk['page']}]"
            context_blocks.append(f"{header}\n{chunk['text']}")

        context = "\n\n---\n\n".join(context_blocks)

        prompt = f"""You are a helpful internal knowledge assistant.
Answer the user's question using ONLY the context provided below.
Always include source citations in the format (Source: filename, Page X).
If the answer is not in the context, say: "I could not find that information in the uploaded documents."

Context:
{context}

Question: {query}
Answer:"""

        response = self.client.models.generate_content(
            model=self.chat_model,
            contents=prompt,
        )
        return response.text, retrieved_chunks

