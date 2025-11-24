import pandas as pd
import numpy as np
from annoy import AnnoyIndex

from models.embeddings import embedding_model  # use MiniLM model

ipc_sections = []
ipc_index = None
VECTOR_SIZE = 384  # all-MiniLM-L6-v2 embedding size


def load_ipc_dataset(csv_path="data/ipc_sections.csv"):
    global ipc_sections, ipc_index

    df = pd.read_csv(csv_path)

    ipc_sections = df.apply(
        lambda row: f"Section {row['Section']}: {row['Description']}",
        axis=1
    ).tolist()

    print(f"[IPC] Loading IPC dataset with {len(ipc_sections)} records...")

    embeddings = embedding_model.encode(ipc_sections).astype("float32")

    index = AnnoyIndex(VECTOR_SIZE, "angular")

    for i, emb in enumerate(embeddings):
        index.add_item(i, emb.tolist())

    index.build(10)  # trees = speed/accuracy tradeoff

    ipc_index = index
    print("[IPC] Annoy index built successfully")


def retrieve_ipc(query, top_k=3):
    global ipc_index, ipc_sections

    if ipc_index is None:
        return ""

    query_embed = embedding_model.encode([query])[0].tolist()

    nearest = ipc_index.get_nns_by_vector(query_embed, top_k)

    return "\n".join(ipc_sections[i] for i in nearest)
