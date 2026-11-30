# embed.py - one shared embedding model, loaded once
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # small, runs on a CPU, outputs 384 numbers per text
_model = None


def embed(texts):
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model.encode(texts, normalize_embeddings=True).tolist()