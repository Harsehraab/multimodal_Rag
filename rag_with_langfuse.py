#!/usr/bin/env python3
"""
Monolithic Multimodal RAG:
- OpenCLIP (local embeddings)
- FAISS (vector search)
- Groq (LLM for final answer)
- Langfuse (observability + traces + spans)

Environment variables required:
- GROQ_API_KEY
Optional Langfuse env vars (if not set, Langfuse becomes a no-op):
- LANGFUSE_PUBLIC_KEY
- LANGFUSE_SECRET_KEY
- LANGFUSE_HOST (default: https://cloud.langfuse.com)

Usage:
pip install groq faiss-cpu pillow numpy torch open_clip_torch langfuse
python rag_mm_faiss_openclip_langfuse.py
"""

import os
import uuid
import sys
import time
import traceback
from typing import List, Tuple

import numpy as np
from PIL import Image

# --- Groq client
from groq import Groq

# --- FAISS
import faiss

# --- Torch + OpenCLIP
import torch
import open_clip

# --- Langfuse (optional)
try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except Exception:
    LANGFUSE_AVAILABLE = False

# ----------------------------
# CONFIG
# ----------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY")
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAIN = "openai"

# How many neighbors to return
DEFAULT_TOP_K = 3

# ----------------------------
# INIT: OpenCLIP model + tokenizer + preprocess
# ----------------------------
print("[*] Loading OpenCLIP model. Device:", DEVICE)
model, _, preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL, pretrained=CLIP_PRETRAIN, device=DEVICE
)
tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

# Determine embedding dimension (text_projection exists on many CLIP variants; fallback)
try:
    EMBED_DIM = model.text_projection.shape[1]
except Exception:
    # Compute from a dummy forward if attribute missing
    with torch.no_grad():
        sample = tokenizer(["hello"]).to(DEVICE)
        emb = model.encode_text(sample)
        EMBED_DIM = emb.shape[-1]

print(f"[*] Embedding dimension: {EMBED_DIM}")

# ----------------------------
# INIT: FAISS index + stores
# ----------------------------
index = faiss.IndexFlatL2(EMBED_DIM)  # L2 on normalized vectors works fine
doc_store: List[str] = []     # text content or image path (string)
meta_store: List[dict] = []   # metadata dict
id_store: List[str] = []      # UUIDs corresponding to entries

# ----------------------------
# INIT: Groq client
# ----------------------------
if GROQ_API_KEY == "YOUR_GROQ_API_KEY" or not GROQ_API_KEY:
    print("[!] Warning: GROQ_API_KEY missing or left as placeholder. Set GROQ_API_KEY env var.")
groq_client = Groq(api_key=GROQ_API_KEY)

# ----------------------------
# INIT: Langfuse (optional / safe)
# ----------------------------
langfuse = None
if LANGFUSE_AVAILABLE and LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
    try:
        langfuse = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST
        )
        print("[*] Langfuse enabled. Host:", LANGFUSE_HOST)
    except Exception as e:
        print("[!] Failed to initialize Langfuse:", e)
        langfuse = None
else:
    if not LANGFUSE_AVAILABLE:
        print("[*] Langfuse SDK not installed. To enable, 'pip install langfuse'.")
    else:
        print("[*] Langfuse credentials not provided. Skipping Langfuse instrumentation.")

# ----------------------------
# Helper: Langfuse helpers (no-ops if not configured)
# ----------------------------
def start_trace(name: str, user_id: str = None, metadata: dict = None):
    """Start and return a Langfuse trace object or a dummy object with no-op methods."""
    metadata = metadata or {}
    if langfuse:
        try:
            trace = langfuse.trace(name=name, user_id=user_id or "anonymous", metadata=metadata)
            return trace
        except Exception as e:
            print("[!] Langfuse start_trace error:", e)
            return DummyTrace()
    return DummyTrace()

class DummySpan:
    def __init__(self, name: str):
        self.name = name
    def __enter__(self): return self
    def __exit__(self, exc_type, exc, tb): pass
    def set_input(self, _): pass
    def set_output(self, _): pass
    def end(self): pass

class DummyTrace:
    def span(self, name: str):
        return DummySpan(name)
    def end(self): pass
    def set_output(self, _): pass
    def set_input(self, _): pass

# If langfuse exists but methods differ, the following minimal wrapper ensures compatibility:
def lf_span(trace, name: str):
    if hasattr(trace, "span"):
        try:
            return trace.span(name=name)
        except Exception:
            # older/newer API differences: create a manual span object if possible
            try:
                s = trace.start_span(name=name)
                return s
            except Exception:
                return DummySpan(name)
    return DummySpan(name)

# ----------------------------
# EMBEDDING FUNCTIONS (instrumented)
# ----------------------------

def embed_text(text: str, trace=None) -> np.ndarray:
    """Return normalized CLIP text embedding (float32 numpy vector)."""
    span = lf_span(trace or DummyTrace(), "embed_text")
    try:
        span.set_input({"text": text})
    except Exception:
        pass

    tokens = tokenizer([text]).to(DEVICE)
    with torch.no_grad():
        emb_t = model.encode_text(tokens)
        emb_t = emb_t / emb_t.norm(dim=-1, keepdim=True)
        vec = emb_t.cpu().numpy().astype("float32")[0]

    try:
        span.set_output({"embedding_dim": int(vec.shape[0])})
    except Exception:
        pass
    try:
        span.end()
    except Exception:
        pass
    return vec

def embed_image(path: str, trace=None) -> np.ndarray:
    """Return normalized CLIP image embedding (float32 numpy vector)."""
    span = lf_span(trace or DummyTrace(), "embed_image")
    try:
        span.set_input({"image_path": path})
    except Exception:
        pass

    img = Image.open(path).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb_i = model.encode_image(img_tensor)
        emb_i = emb_i / emb_i.norm(dim=-1, keepdim=True)
        vec = emb_i.cpu().numpy().astype("float32")[0]

    try:
        span.set_output({"embedding_dim": int(vec.shape[0])})
    except Exception:
        pass
    try:
        span.end()
    except Exception:
        pass
    return vec

# ----------------------------
# INDEXING
# ----------------------------
def index_text(text: str, trace=None) -> str:
    """Index a text document and return its id."""
    span = lf_span(trace or DummyTrace(), "index_text")
    span.set_input({"text_preview": text[:200]})
    emb = embed_text(text, trace=trace).reshape(1, -1)
    doc_id = str(uuid.uuid4())

    index.add(emb)
    doc_store.append(text)
    meta_store.append({"type": "text"})
    id_store.append(doc_id)

    span.set_output({"doc_id": doc_id})
    span.end()
    print(f"[+] Indexed TEXT id={doc_id}")
    return doc_id

def index_image(path: str, trace=None) -> str:
    """Index an image file path and return its id."""
    span = lf_span(trace or DummyTrace(), "index_image")
    span.set_input({"path": path})
    emb = embed_image(path, trace=trace).reshape(1, -1)
    doc_id = str(uuid.uuid4())

    index.add(emb)
    doc_store.append(path)
    meta_store.append({"type": "image", "path": path})
    id_store.append(doc_id)

    span.set_output({"doc_id": doc_id})
    span.end()
    print(f"[+] Indexed IMAGE id={doc_id} path={path}")
    return doc_id

# ----------------------------
# RETRIEVAL
# ----------------------------
def retrieve_by_text(query: str, top_k: int = DEFAULT_TOP_K, trace=None) -> Tuple[List[str], List[dict], List[str], np.ndarray]:
    """Return (docs, metas, ids, distances)."""
    span = lf_span(trace or DummyTrace(), "vector_retrieval_text")
    span.set_input({"query_preview": query[:200], "k": top_k})
    q_emb = embed_text(query, trace=trace).reshape(1, -1)
    distances, indices = index.search(q_emb, top_k)

    # indices may contain -1 if less entries than k
    idxs = [int(i) for i in indices[0] if int(i) >= 0]
    docs = [doc_store[i] for i in idxs]
    metas = [meta_store[i] for i in idxs]
    ids = [id_store[i] for i in idxs]
    dist_arr = distances[0][:len(idxs)] if len(idxs) > 0 else np.array([])

    span.set_output({"retrieved_count": len(docs), "ids": ids})
    span.end()
    return docs, metas, ids, dist_arr

def retrieve_by_image(path: str, top_k: int = DEFAULT_TOP_K, trace=None) -> Tuple[List[str], List[dict], List[str], np.ndarray]:
    span = lf_span(trace or DummyTrace(), "vector_retrieval_image")
    span.set_input({"image_path": path, "k": top_k})
    q_emb = embed_image(path, trace=trace).reshape(1, -1)
    distances, indices = index.search(q_emb, top_k)

    idxs = [int(i) for i in indices[0] if int(i) >= 0]
    docs = [doc_store[i] for i in idxs]
    metas = [meta_store[i] for i in idxs]
    ids = [id_store[i] for i in idxs]
    dist_arr = distances[0][:len(idxs)] if len(idxs) > 0 else np.array([])

    span.set_output({"retrieved_count": len(docs), "ids": ids})
    span.end()
    return docs, metas, ids, dist_arr

# ----------------------------
# LLM CALL (Groq) instrumented
# ----------------------------
def groq_answer(query: str, docs: List[str], trace=None) -> str:
    """Send prompt to Groq with retrieved docs. Returns model reply text."""
    span = lf_span(trace or DummyTrace(), "groq_llm_call")
    span.set_input({"query_preview": query[:200], "retrieved_count": len(docs)})

    context = "\n".join(docs) if docs else ""
    prompt = f"""
You are an assistant that answers using provided context.
If the context is empty, answer concisely and say you don't have extra context.

--- Retrieved Context ---
{context}

--- User Query ---
{query}

Answer clearly and factually.
"""

    try:
        completion = groq_client.chat.completions.create(
            model="mixtral-8x7b-32768",
            messages=[{"role": "user", "content": prompt}]
        )
        reply = completion.choices[0].message.content
    except Exception as e:
        # Capture error in span and fallback
        try:
            span.set_output({"error": str(e)})
        except Exception:
            pass
        print("[!] Groq call failed:", e)
        traceback.print_exc(file=sys.stdout)
        reply = "Error: failed to call Groq LLM."

    span.set_output({"response_preview": reply[:500]})
    span.end()
    return reply

# ----------------------------
# Demo main flow with Langfuse trace
# ----------------------------
def demo_run():
    # create a top-level trace for this user query
    trace = start_trace(name="multimodal_rag_query", user_id="user_1", metadata={"mode": "faiss+openclip"})
    try:
        # Add some sample texts (idempotent for demo; in production you should persist index)
        t1_id = index_text("Lions are social big cats that live in groups called prides.", trace=trace)
        t2_id = index_text("Tigers are solitary big cats native to Asia.", trace=trace)

        # Optionally index an image if present in working dir
        sample_image = "lion.jpg"
        if os.path.exists(sample_image):
            img_id = index_image(sample_image, trace=trace)
        else:
            print("[*] No sample image found at 'lion.jpg' (optional).")

        # Perform a retrieval + final answer
        user_query = "Tell me about lions and their social structure."
        trace.set_input({"user_query": user_query})

        docs, metas, ids, dists = retrieve_by_text(user_query, top_k=3, trace=trace)
        print("\n[+] Retrieved docs (top):")
        for i, d in enumerate(docs):
            print(f"  {i+1}. ({ids[i]}) {meta_store[i].get('type','?')} - preview: {d[:150]}")

        # Call LLM and get answer
        answer = groq_answer(user_query, docs, trace=trace)
        print("\n=== Final Answer ===\n")
        print(answer)
        print("\n====================\n")

        trace.set_output({"answer_preview": answer[:400], "retrieved_ids": ids})
    except Exception as e:
        print("[!] Error during demo_run:", e)
        traceback.print_exc(file=sys.stdout)
        try:
            trace.set_output({"error": str(e)})
        except Exception:
            pass
    finally:
        try:
            trace.end()
        except Exception:
            pass

# ----------------------------
# CLI helpers for indexing and querying
# ----------------------------
def index_sample_texts():
    index_text("A domestic cat is a small carnivorous mammal (Felis catus).")
    index_text("Elephants are the largest land animals and have strong social groups.")
    index_text("Dolphins are highly social marine mammals known for intelligence.")

def interactive_loop():
    print("Interactive RAG shell. Commands:")
    print("  idx_text <TEXT>          - index text")
    print("  idx_img <IMAGE_PATH>     - index image file")
    print("  query <QUESTION>         - query by text (retrieval + groq)")
    print("  query_img <IMAGE_PATH>   - query by image (retrieval + groq)")
    print("  exit                     - quit")
    print("")
    trace = start_trace(name="interactive_session", user_id="interactive_user")
    while True:
        try:
            raw = input("rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not raw:
            continue
        if raw.lower() == "exit":
            break
        parts = raw.split(" ", 1)
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if cmd == "idx_text" and arg:
            index_text(arg, trace=trace)
        elif cmd == "idx_img" and arg:
            if os.path.exists(arg):
                index_image(arg, trace=trace)
            else:
                print("Image not found:", arg)
        elif cmd == "query" and arg:
            docs, metas, ids, dists = retrieve_by_text(arg, top_k=3, trace=trace)
            print("[+] Retrieved:", ids)
            answer = groq_answer(arg, docs, trace=trace)
            print("=>", answer)
        elif cmd == "query_img" and arg:
            if os.path.exists(arg):
                docs, metas, ids, dists = retrieve_by_image(arg, top_k=3, trace=trace)
                print("[+] Retrieved:", ids)
                answer = groq_answer(f"Based on this image: {arg}. Describe/answer.", docs, trace=trace)
                print("=>", answer)
            else:
                print("Image not found:", arg)
        else:
            print("Unknown command or missing argument.")

    try:
        trace.end()
    except Exception:
        pass

# ----------------------------
# Entry point
# ----------------------------
if __name__ == "__main__":
    # Basic CLI: demo or interactive
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "demo":
            demo_run()
            sys.exit(0)
        elif cmd == "interactive":
            interactive_loop()
            sys.exit(0)
        else:
            print("Unknown arg. Use 'demo' or 'interactive'. Running demo by default.")
            demo_run()
    else:
        demo_run()
