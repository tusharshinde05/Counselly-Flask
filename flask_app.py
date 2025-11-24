from flask import Flask, request, jsonify, render_template, session
import os
import uuid
from dotenv import load_dotenv

from models.llm import get_chatgroq_model
from models.embeddings import retrieve, process_document, clear_session_store
from models.ipc_embeddings import load_ipc_dataset, retrieve_ipc

# Load environment variables from .env
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "default_secret_key")

# Upload directory
UPLOAD_FOLDER = "data/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load models once only
chat_model = get_chatgroq_model()
load_ipc_dataset()

SYSTEM_PROMPT = """
You are Counsely - a legal assistant chatbot helping Indian citizens with legal IPC and general legal guidance.
Respond concisely & support with IPC references when necessary.
"""

# --------- SESSION MANAGEMENT ----------

@app.before_request
def assign_session():
    """Assign a new unique session id if missing."""
    if "session_id" not in session:
        new_id = str(uuid.uuid4())
        session["session_id"] = new_id
        print(f"[SESSION CREATED] {new_id}")


def should_use_ipc(user_query: str) -> bool:
    """Heuristic: only use IPC RAG when query looks legal/section-related."""
    q = user_query.lower()
    if any(word in q for word in ["ipc", "section", "sec ", "punishment", "bailable", "non-bailable", "cognizable"]):
        return True
    if any(ch.isdigit() for ch in q):  # e.g. '376', '420'
        return True
    return False


def get_chat_response(user_query: str, session_id: str):
    try:
        # 1) RAG from uploaded documents (per session)
        rag_context = retrieve(session_id, user_query)

        # 2) IPC retrieval (only if query looks legal / IPC-like)
        ipc_context = retrieve_ipc(user_query) if should_use_ipc(user_query) else ""

        # 3) Combine context
        full_context = ""
        if rag_context:
            full_context += f"\n📂 Document Context:\n{rag_context}"
        if ipc_context:
            full_context += f"\n📌 IPC Context:\n{ipc_context}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{user_query}\n\n{full_context}"}
        ]

        response_text = chat_model.invoke(messages)
        if hasattr(response_text, "content"):
            response_text = response_text.content

        return {"response": response_text}

    except Exception as e:
        print(f"[ERROR] {e}")
        return {"error": str(e)}


# ---------- ROUTES ----------

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    query = data.get("query", "")
    return jsonify(get_chat_response(query, session["session_id"]))


@app.route("/upload", methods=["POST"])
def upload():
    try:
        file = request.files["file"]
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)

        # Save file
        file.save(file_path)

        # Process & REPLACE stored embeddings for this session
        process_document(session["session_id"], file_path)

        return jsonify({"message": "Document uploaded & embeddings updated for this session!"})

    except Exception as e:
        print(f"[UPLOAD ERROR] {e}")
        return jsonify({"error": str(e)}), 400


@app.route("/", methods=["GET"])
def home():
    """Visiting / starts with a fresh session + cleared RAG memory."""
    sid = session.get("session_id")
    if sid:
        clear_session_store(sid)   # drop any stored docs for this session
    session.clear()
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
