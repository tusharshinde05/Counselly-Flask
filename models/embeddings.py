import os
from PyPDF2 import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from annoy import AnnoyIndex

# Load embedding model once
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
VECTOR_SIZE = embedding_model.get_sentence_embedding_dimension()

# Per-session in-memory store
# { session_id: {"documents": [chunk1, ...], "index": AnnoyIndex or None} }
SESSION_DATA = {}


def clear_session_store(session_id: str):
    """Remove all RAG data for a given session."""
    SESSION_DATA.pop(session_id, None)


def _get_store(session_id: str):
    if session_id not in SESSION_DATA:
        SESSION_DATA[session_id] = {"documents": [], "index": None}
    return SESSION_DATA[session_id]


def _extract_pdf(path: str) -> str:
    text = ""
    reader = PdfReader(path)
    for page in reader.pages:
        extracted = page.extract_text() or ""
        text += extracted
    return text


def _extract_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _chunk(text: str, size: int = 500, overlap: int = 50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def process_document(session_id: str, file_path: str):
    """Reset and rebuild the doc index for this session from the given file."""
    # ALWAYS start fresh for this session
    SESSION_DATA[session_id] = {"documents": [], "index": None}
    store = SESSION_DATA[session_id]

    if file_path.endswith(".pdf"):
        raw_text = _extract_pdf(file_path)
    elif file_path.endswith(".docx"):
        raw_text = _extract_docx(file_path)
    else:
        print(f"[RAG] Unsupported file type: {file_path}")
        return

    raw_text = raw_text.strip()
    if not raw_text:
        print("[RAG] Uploaded file has no extractable text.")
        return

    documents = _chunk(raw_text)
    embeddings = embedding_model.encode(documents).astype("float32")

    index = AnnoyIndex(VECTOR_SIZE, "angular")
    for i, emb in enumerate(embeddings):
        index.add_item(i, emb.tolist())
    index.build(10)  # speed/accuracy trade-off

    store["documents"] = documents
    store["index"] = index

    print(f"[RAG] Session {session_id}: indexed {len(documents)} chunks.")


def retrieve(session_id: str, query: str, top_k: int = 3) -> str:
    store = _get_store(session_id)

    if not store["documents"] or store["index"] is None:
        return ""  # no docs for this session

    query_embed = embedding_model.encode([query])[0].tolist()

    idxs = store["index"].get_nns_by_vector(query_embed, top_k)
    chunks = [store["documents"][i] for i in idxs]

    return "\n".join(chunks)
