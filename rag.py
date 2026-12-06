from pathlib import Path
import re
import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm
import mock_llm

POLICY_DIR = "./data/policies"
FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def load_policies(policy_dir=POLICY_DIR):
    docs = {}
    policy_dir = Path(policy_dir)
    for file_path in sorted(policy_dir.iterdir()):
        if file_path.suffix == ".txt":
            with open(file_path, "r") as f:
                docs[file_path.name] = f.read().strip()
    return docs


def build_collection(client=None, name="policy_chunks", size=400, overlap=60, policy_dir=POLICY_DIR):
    if client is None:
        client = chromadb.Client()
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name=name)

    ef = embedding_functions.ONNXMiniLM_L6_V2()
    col = client.create_collection(
        name=name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    docs = load_policies(policy_dir)
    ids, texts, metas = [], [], []
    counts = {}
    for fname, body in docs.items():
        chunks = chunk_text(body, size=size, overlap=overlap)
        counts[fname] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(fname + "#" + str(idx))
            texts.append(chunk)
            metas.append({"source": fname, "chunk": idx})

    col.add(ids=ids, documents=texts, metadatas=metas)
    return col, counts


def retrieve(collection, query, k=3):
    res = collection.query(query_texts=[query], n_results=k)
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta["source"],
            "chunk": meta["chunk"],
            "similarity": 1.0 - dist,
            "text": text,
        })
    return hits


def answer(collection, question, threshold=0.32, k=3, grounded=True):
    if grounded:
        hits = retrieve(collection, question, k=k)
        best_sim = hits[0]["similarity"] if hits else 0.0
        if best_sim < threshold:
            return FALLBACK_ANSWER, [], hits
        sources = [h["source"] for h in hits]
        context = ""
        for h in hits:
            context += "[" + h["source"] + "]\n"
            context += h["text"] + "\n\n"
        sys_msg = (
            "POLICY ASSISTANT. Answer using ONLY the context below. "
            f"If the context does not answer the question, reply: {FALLBACK_ANSWER}"
        )
        usr_msg = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    else:
        hits, sources = [], []
        sys_msg = "POLICY ASSISTANT. Answer the question."
        usr_msg = question

    reply = call_llm([
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": usr_msg},
    ])
    return reply, sources, hits


def get_words(text):
    words = re.findall(r"[a-z]+", text.lower())
    return set(words) - mock_llm.STOP


def keyword_baseline(question, docs):
    q_words = get_words(question)
    best_file = None
    best_count = -1

    for fname in sorted(docs):
        doc_words = get_words(docs[fname])
        shared_count = sum(1 for w in q_words if w in doc_words)

        if shared_count > best_count:
            best_count = shared_count
            best_file = fname

    return best_file
