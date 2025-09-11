import os
import tempfile
import pandas as pd
from PyPDF2 import PdfReader
from docx import Document
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ----------------------------
# Models
# ----------------------------

# Hugging Face path to your fine-tuned Legal-BERT
HF_MODEL_PATH = "Tushar0505/fine-tuned-legal-bert"

# Load fine-tuned Legal-BERT directly from Hugging Face
try:
    legal_embedding_model = SentenceTransformer(HF_MODEL_PATH)
except Exception as e:
    print(f"Failed to load fine-tuned model from Hugging Face ({HF_MODEL_PATH}), falling back to pre-trained Legal-BERT. Error: {e}")
    legal_embedding_model = SentenceTransformer("nlpaueb/legal-bert-base-uncased")

# Pre-trained embedding model for RAG documents
rag_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ----------------------------
# IPC Dataset embeddings
# ----------------------------
ipc_sections = []
ipc_embeddings = None

def load_ipc_dataset(csv_path="data/ipc_sections.csv"):
    global ipc_sections, ipc_embeddings
    df = pd.read_csv(csv_path)
    ipc_sections = df.apply(lambda row: f"Section {row['Section']}: {row['Description']}", axis=1).tolist()
    if ipc_sections:
        ipc_embeddings = legal_embedding_model.encode(ipc_sections, convert_to_tensor=True)

# ----------------------------
# Utility: Chunk text
# ----------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# ----------------------------
# Utility: Process file
# ----------------------------
def process_file(file):
    text = ""
    if isinstance(file, str):
        # File path
        if file.endswith(".pdf"):
            reader = PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() or ""
        elif file.endswith(".txt"):
            with open(file, "r", encoding="utf-8") as f:
                text = f.read()
        elif file.endswith(".docx"):
            doc = Document(file)
            text = "\n".join([p.text for p in doc.paragraphs])
        elif file.endswith(".xlsx"):
            df = pd.read_excel(file)
            text = df.astype(str).agg(" ".join, axis=1).to_string()
        elif file.endswith(".csv"):
            df = pd.read_csv(file)
            text = df.astype(str).agg(" ".join, axis=1).to_string()
    else:
        # File-like object (uploaded via Streamlit)
        if file.name.endswith(".pdf"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file.read())
                tmp_file_path = tmp_file.name
            reader = PdfReader(tmp_file_path)
            for page in reader.pages:
                text += page.extract_text() or ""
            os.remove(tmp_file_path)
        elif file.name.endswith(".txt"):
            text = file.read().decode("utf-8")
        elif file.name.endswith(".docx"):
            doc = Document(file)
            text = "\n".join([p.text for p in doc.paragraphs])
        elif file.name.endswith(".xlsx"):
            df = pd.read_excel(file)
            text = df.astype(str).agg(" ".join, axis=1).to_string()
        elif file.name.endswith(".csv"):
            df = pd.read_csv(file)
            text = df.astype(str).agg(" ".join, axis=1).to_string()
    return text

# ----------------------------
# RAG Documents
# ----------------------------
documents = []
doc_embeddings = None

def add_documents(uploaded_files):
    global documents, doc_embeddings
    for file in uploaded_files:
        raw_text = process_file(file)
        if raw_text.strip():
            chunks = chunk_text(raw_text)
            documents.extend(chunks)
    if documents:
        doc_embeddings = rag_embedding_model.encode(documents, convert_to_tensor=True)

def embed_and_retrieve(query, top_k=3):
    """
    Retrieve relevant chunks from uploaded documents using RAG embeddings.
    """
    global documents, doc_embeddings
    if not documents or doc_embeddings is None:
        return ""
    query_embedding = rag_embedding_model.encode([query], convert_to_tensor=True)
    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]
    return "\n".join([documents[i] for i in top_indices])

# ----------------------------
# IPC Retrieval
# ----------------------------
def retrieve_ipc(query, top_k=3):
    """
    Retrieve relevant IPC sections from the dataset.
    """
    global ipc_sections, ipc_embeddings
    if not ipc_sections or ipc_embeddings is None:
        return ""
    query_embedding = legal_embedding_model.encode([query], convert_to_tensor=True)
    similarities = cosine_similarity(query_embedding, ipc_embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]
    return "\n".join([ipc_sections[i] for i in top_indices])

# ----------------------------
# Legal dataset retrieval
# ----------------------------
def retrieve_legal(query, top_k=3, legal_texts=None, legal_embeddings=None):
    """
    Retrieve top-k results from multi-format legal datasets.
    """
    if not legal_texts or not legal_embeddings:
        return ""
    query_embedding = legal_embedding_model.encode([query], convert_to_tensor=True)
    similarities = cosine_similarity(query_embedding, legal_embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]
    return "\n".join([legal_texts[i] for i in top_indices])
