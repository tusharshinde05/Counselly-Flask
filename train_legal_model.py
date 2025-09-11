import os
import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from PyPDF2 import PdfReader
from docx import Document

from google.colab import drive
drive.mount('/content/drive')

def process_file(file):
    text = ""

    if isinstance(file, str):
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
        if file.name.endswith(".pdf"):
            import tempfile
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

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def load_legal_training_data(file_paths):
    texts = []
    for path in file_paths:
        if not os.path.exists(path):
            print(f"⚠️ File not found: {path}")
            continue
        try:
            raw_text = process_file(path)
            chunks = chunk_text(raw_text)
            texts.extend(chunks)
        except Exception as e:
            print(f"⚠️ Skipping {path}, error: {e}")
    return texts

def train_model(
    output_path="/content/drive/My Drive/AI CHATBOT/fine_tuned_legal_model",
    epochs=2,
    batch_size=16
):

    file_paths = [
        "/content/drive/My Drive/AI CHATBOT/DATA/ipc_sections.csv",
        "/content/drive/My Drive/AI CHATBOT/DATA/FIR_DATASET.csv",
        "/content/drive/My Drive/AI CHATBOT/DATA/Indian Penal Code Book.pdf",
    ]

    texts = load_legal_training_data(file_paths)
    if not texts:
        print("❌ No texts loaded. Check file paths.")
        return

    examples = [InputExample(texts=[txt, txt], label=1.0) for txt in texts]

    model = SentenceTransformer("nlpaueb/legal-bert-base-uncased")

    train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.CosineSimilarityLoss(model)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=100,
        show_progress_bar=True
    )

    os.makedirs(output_path, exist_ok=True)
    model.save(output_path)
    print(f"✅ Fine-tuned model saved at {output_path}")

if __name__ == "__main__":
    train_model()
