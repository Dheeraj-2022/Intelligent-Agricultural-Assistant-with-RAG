"""Retrieval-augmented generation utilities for agricultural Q&A."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Representation of a knowledge base document."""

    title: str
    content: str
    path: Path | None = None


@dataclass
class RetrievalResult:
    """Container for retrieval results with similarity scores."""

    document: Document
    score: float


@dataclass
class Answer:
    """Model answer with citations."""

    text: str
    citations: List[Tuple[int, Document]] = field(default_factory=list)


class RAGAssistant:
    """Retrieval-augmented generator for agricultural questions."""

    def __init__(
        self,
        kb_dir: Optional[str] = None,
        index_dir: Optional[str] = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        llm_model_name: str = "google/flan-t5-base",
        device: Optional[str] = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.kb_dir = Path(kb_dir) if kb_dir else project_root / "data" / "knowledge_base"
        self.index_dir = Path(index_dir) if index_dir else project_root / "models" / "embeddings"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model_name
        self.llm_model_name = llm_model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.embedding_model: SentenceTransformer | None = None
        self.index: faiss.Index | None = None
        self.docstore: Dict[int, Document] = {}
        self.llm_pipeline = None
        self.chat_history: List[Tuple[str, str]] = []

        self._load_embedding_model()
        self._load_llm()
        if not self._load_index():
            self.build_index()

    # ------------------------------------------------------------------
    # Model loading
    def _load_embedding_model(self) -> None:
        logger.info("Loading embedding model: %s", self.embedding_model_name)
        try:
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
        except Exception as exc:  # pragma: no cover - external download
            logger.error("Failed to load embedding model %s: %s", self.embedding_model_name, exc)
            raise

    def _load_llm(self) -> None:
        logger.info("Loading LLM: %s", self.llm_model_name)
        try:
            self.llm_pipeline = pipeline(
                "text2text-generation",
                model=self.llm_model_name,
                tokenizer=self.llm_model_name,
                device=0 if self.device == "cuda" else -1,
            )
        except Exception as exc:  # pragma: no cover - external download
            logger.error("Failed to load LLM %s: %s", self.llm_model_name, exc)
            raise

    # ------------------------------------------------------------------
    # Index building/loading
    def _load_documents(self) -> List[Document]:
        if not self.kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_dir}")

        documents: List[Document] = []
        for file in sorted(self.kb_dir.glob("*.txt")):
            content = file.read_text(encoding="utf-8").strip()
            if not content:
                continue
            documents.append(Document(title=file.stem, content=content, path=file))

        if not documents:
            raise RuntimeError(f"No .txt documents found in {self.kb_dir}")
        return documents

    def build_index(self) -> None:
        """Build a FAISS index from the knowledge base."""

        if self.embedding_model is None:
            raise RuntimeError("Embedding model is not loaded")

        documents = self._load_documents()
        texts = [doc.content for doc in documents]
        logger.info("Computing embeddings for %d documents", len(texts))
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, batch_size=32, show_progress_bar=False)
        faiss.normalize_L2(embeddings)

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.docstore = {i: doc for i, doc in enumerate(documents)}

        faiss.write_index(self.index, str(self.index_dir / "faiss_index.bin"))
        doc_payload = {
            i: {
                "title": doc.title,
                "content": doc.content,
                "path": str(doc.path) if doc.path else None,
            }
            for i, doc in self.docstore.items()
        }
        (self.index_dir / "docstore.json").write_text(
            json.dumps(doc_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("FAISS index built with %d documents", len(documents))

    def _load_index(self) -> bool:
        index_path = self.index_dir / "faiss_index.bin"
        docstore_path = self.index_dir / "docstore.json"
        if not (index_path.exists() and docstore_path.exists()):
            return False
        try:
            self.index = faiss.read_index(str(index_path))
            raw = json.loads(docstore_path.read_text(encoding="utf-8"))
            self.docstore = {
                int(k): Document(
                    title=v.get("title", ""),
                    content=v.get("content", ""),
                    path=Path(v["path"]) if v.get("path") else None,
                )
                for k, v in raw.items()
            }
            logger.info("Loaded FAISS index with %d documents", len(self.docstore))
            return True
        except Exception as exc:  # pragma: no cover - corrupt files
            logger.warning("Failed to load index: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Retrieval and generation
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if not query:
            raise ValueError("Query must be non-empty")
        if self.index is None or not self.docstore:
            raise RuntimeError("Vector index is not available; build the index first.")
        if self.embedding_model is None:
            raise RuntimeError("Embedding model is not loaded")

        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, top_k)

        results: List[RetrievalResult] = []
        for idx, score in zip(indices[0], scores[0]):
            doc = self.docstore.get(int(idx))
            if doc:
                results.append(RetrievalResult(document=doc, score=float(score)))
        return results

    def _construct_prompt(
        self,
        query: str,
        retrieved: Sequence[RetrievalResult],
        history: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> str:
        """Create an instruction prompt with citations and short history."""

        history_text = "".join([f"\nUser: {u}\nAssistant: {a}" for u, a in (history or [])[-3:]])
        source_chunks = []
        for idx, result in enumerate(retrieved, start=1):
            snippet = result.document.content[:600]
            source_chunks.append(f"[{idx}] {result.document.title}: {snippet}")
        sources_text = "\n".join(source_chunks)

        prompt = (
            "You are an agricultural assistant. Use the provided sources to answer the user's question. "
            "Cite sources using [number] and keep responses concise (<= 6 sentences). If unsure, say so.\n"
        )
        if history_text:
            prompt += f"Conversation so far:{history_text}\n"
        prompt += f"Sources:\n{sources_text}\n\nQuestion: {query}\nAnswer:"
        return prompt

    def generate_answer(self, query: str, top_k: int = 5) -> Answer:
        retrieved = self.retrieve(query, top_k=top_k)
        prompt = self._construct_prompt(query, retrieved, self.chat_history)

        try:
            outputs = self.llm_pipeline(prompt, max_length=256, temperature=0.1, do_sample=False)
            text = outputs[0]["generated_text"].strip()
        except Exception as exc:  # pragma: no cover - external inference
            logger.error("LLM generation failed: %s", exc)
            text = "I encountered an error while generating an answer."

        citations: List[Tuple[int, Document]] = []
        for i, result in enumerate(retrieved, start=1):
            if f"[{i}]" in text or i <= 2:  # ensure at least a couple of citations
                citations.append((i, result.document))
        return Answer(text=text, citations=citations)

    def ask(self, question: str, top_k: int = 5) -> Answer:
        """Generate an answer and append to conversation history."""

        answer = self.generate_answer(question, top_k=top_k)
        self.chat_history.append((question, answer.text))
        return answer


def main() -> None:  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="RAG assistant CLI")
    parser.add_argument("--build-index", action="store_true", help="Rebuild the FAISS index and exit")
    parser.add_argument("--query", type=str, help="Question to ask the assistant")
    parser.add_argument("--top_k", type=int, default=5, help="Number of documents to retrieve")
    args = parser.parse_args()

    assistant = RAGAssistant()
    if args.build_index:
        assistant.build_index()
        print("Index built successfully.")
    elif args.query:
        answer = assistant.ask(args.query, top_k=args.top_k)
        print(answer.text)
        if answer.citations:
            print("\nSources:")
            for idx, doc in answer.citations:
                print(f"[{idx}] {doc.title}")
    else:
        parser.print_help()


if __name__ == "__main__":  # pragma: no cover
    main()
