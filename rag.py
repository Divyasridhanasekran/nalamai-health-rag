"""Core RAG pipeline for NalamAI.

Flow: load documents -> split into chunks -> embed -> store in FAISS -> retrieve.
Heavy libraries are imported inside functions so the file loads fast
and the chunking logic can be tested on its own.
"""
import json
import re
from pathlib import Path

DOCS_DIR = Path("docs")
INDEX_DIR = Path("index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, free, runs on CPU
CHUNK_WORDS = 200      # size of each chunk (tune this in your evaluation!)
OVERLAP_WORDS = 40     # words shared between neighbouring chunks
MIN_SCORE = 0.55       # below this similarity we say "I don't know" (tune it!)


def load_documents(docs_dir=DOCS_DIR):
    """Read every PDF / txt / md file in docs/ and return a list of pages."""
    from pypdf import PdfReader

    pages = []
    for path in sorted(Path(docs_dir).glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"source": path.name, "page": number, "text": text})
        elif suffix in {".txt", ".md"}:
            pages.append({"source": path.name, "page": 1,
                          "text": path.read_text(encoding="utf-8")})
    return pages


def clean(text):
    """Collapse extra spaces and line breaks."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_pages(pages, chunk_words=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split each page into overlapping word-based chunks, keeping the source."""
    chunks = []
    step = chunk_words - overlap
    for page in pages:
        words = clean(page["text"]).split()
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_words]
            if len(piece) >= 30:  # ignore tiny fragments
                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "text": " ".join(piece),
                })
            if start + chunk_words >= len(words):
                break
    return chunks


def build_index():
    """Create the FAISS index from the documents in docs/ and save it to index/."""
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks = chunk_pages(load_documents())
    if not chunks:
        raise SystemExit("No readable documents found in docs/. Add PDFs first.")

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode([c["text"] for c in chunks],
                              normalize_embeddings=True, show_progress_bar=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine (normalised)
    index.add(np.asarray(embeddings, dtype="float32"))

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks from {len(set(c['source'] for c in chunks))} documents.")


def index_exists():
    return (INDEX_DIR / "faiss.index").exists() and (INDEX_DIR / "chunks.json").exists()


class Retriever:
    """Loads the saved index and finds the chunks closest to a question."""

    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.model = SentenceTransformer(EMBED_MODEL)

    def search(self, question, k=4):
        import numpy as np

        query = self.model.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(query, dtype="float32"), k)
        return [dict(self.chunks[i], score=float(s))
                for s, i in zip(scores[0], ids[0]) if i != -1]


if __name__ == "__main__":
    build_index()
