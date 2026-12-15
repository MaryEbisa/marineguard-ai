"""FAISS + SentenceTransformer document indexer and retriever for MarineGuard AI."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


class MarineDebrisRAGRetriever:
    """Indexes marine debris policy/science documents and retrieves cited chunks."""

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 550,
        chunk_overlap: int = 100,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index = None
        self.chunks: List[Dict[str, Any]] = []

    def _chunk_text(self, text: str, source_name: str, section_hint: str = "") -> List[Dict[str, Any]]:
        clean_text = " ".join(text.split())
        if not clean_text:
            return []

        chunks = []
        start = 0
        step = max(self.chunk_size - self.chunk_overlap, 1)
        chunk_idx = 0
        while start < len(clean_text):
            snippet = clean_text[start : start + self.chunk_size].strip()
            if snippet:
                chunks.append(
                    {
                        "chunk_id": f"{source_name}::chunk_{chunk_idx}",
                        "source_file": source_name,
                        "section": section_hint or f"chunk_{chunk_idx}",
                        "text": snippet,
                    }
                )
                chunk_idx += 1
            start += step
        return chunks

    def _load_documents(self, docs_dir: Union[str, Path]) -> List[Dict[str, Any]]:
        docs_path = Path(docs_dir)
        all_chunks: List[Dict[str, Any]] = []

        for file_path in sorted(docs_path.iterdir()):
            if file_path.suffix.lower() in {".md", ".txt"}:
                raw = file_path.read_text(encoding="utf-8")
                sections = raw.split("\n## ")
                for i, sec in enumerate(sections):
                    lines = sec.strip().splitlines()
                    if not lines:
                        continue
                    header = lines[0].lstrip("# ").strip()
                    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
                    all_chunks.extend(
                        self._chunk_text(body, file_path.name, section_hint=header)
                    )
            elif file_path.suffix.lower() == ".pdf":
                reader = PdfReader(str(file_path))
                for page_num, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    all_chunks.extend(
                        self._chunk_text(
                            page_text, file_path.name, section_hint=f"page_{page_num}"
                        )
                    )
        return all_chunks

    def build_and_save_index(
        self, docs_dir: Union[str, Path], index_dir: Union[str, Path]
    ) -> int:
        """Chunk documents, compute normalized embeddings, and save FAISS + metadata."""
        self.chunks = self._load_documents(docs_dir)
        if not self.chunks:
            raise ValueError(f"No readable documents found in {docs_dir}")

        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        out_path = Path(index_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_path / "marine_debris.faiss"))
        with open(out_path / "chunks_metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "embedding_model": self.embedding_model_name,
                    "chunks": self.chunks,
                },
                f,
                indent=2,
            )
        return len(self.chunks)

    def load_index(self, index_dir: Union[str, Path]) -> None:
        """Load prebuilt FAISS index and chunk metadata from disk."""
        idx_path = Path(index_dir)
        self.index = faiss.read_index(str(idx_path / "marine_debris.faiss"))
        with open(idx_path / "chunks_metadata.json", "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.chunks = payload["chunks"]

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top_k most relevant passages with similarity scores and citations."""
        if self.index is None or not self.chunks:
            raise RuntimeError("Index is not loaded. Call build_and_save_index or load_index first.")

        q_vec = self.embedder.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype="float32")
        scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = dict(self.chunks[idx])
            item["similarity"] = round(float(score), 4)
            results.append(item)
        return results

    def retrieve_for_prediction(
        self, prediction: Dict[str, Any], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Build a structured retrieval query from MarineGuardPriorityPredictor output."""
        detected_classes = sorted(
            {d["class_name"] for d in prediction.get("detections", [])}
        )
        band = prediction.get("priority_band", "Unknown")
        score = prediction.get("priority_score", 0.0)

        if detected_classes:
            classes_str = ", ".join(detected_classes).replace("_", " ")
            query = (
                f"Ecological risks, entanglement hazards, material persistence, and MARPOL "
                f"regulations for underwater marine debris: {classes_str}. "
                f"Triage priority band: {band} ({score}/100)."
            )
        else:
            query = (
                "General marine debris triage criteria, benthic habitat assessment, "
                "and monitoring guidelines when no debris objects are detected."
            )
        return self.retrieve(query=query, top_k=top_k)
