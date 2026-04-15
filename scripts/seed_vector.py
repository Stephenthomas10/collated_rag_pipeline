"""
seed_vector.py — upload demo text chunks to Turbopuffer.

Run: python scripts/seed_vector.py

Uploads the same chunks defined in vector_tool.MOCK_CHUNKS so that
the real Turbopuffer namespace matches the mock data exactly.

Requires TURBOPUFFER_API_KEY in .env.
Set MOCK_VECTOR=true to skip (mock data is already embedded in vector_tool.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.logger import get_logger
from app.tools.vector_tool import MOCK_CHUNKS

log = get_logger(__name__)


def _make_pseudo_vector(text: str) -> list[float]:
    """
    Simple deterministic pseudo-embedding (128-dim).
    Replace with a real embedding model in production.
    """
    import hashlib
    digest = hashlib.sha256(text.encode()).digest()
    # Normalise bytes to floats in [0, 1]
    vec = [b / 255.0 for b in digest[:128]]
    # Pad to 128 dims if needed
    while len(vec) < 128:
        vec.append(0.0)
    return vec[:128]


def seed() -> None:
    if settings.mock_vector:
        print("MOCK_VECTOR=true — skipping Turbopuffer seed (mock data is in vector_tool.py)")
        return

    if not settings.turbopuffer_api_key:
        print("No TURBOPUFFER_API_KEY set. Set it in .env or use MOCK_VECTOR=true.")
        sys.exit(1)

    try:
        import turbopuffer as tpuf
    except ImportError:
        print("turbopuffer package not installed. Run: pip install turbopuffer")
        sys.exit(1)

    tpuf.api_key = settings.turbopuffer_api_key
    ns = tpuf.Namespace(settings.turbopuffer_namespace)

    log.info("Seeding Turbopuffer namespace: %s", settings.turbopuffer_namespace)

    vectors = []
    for chunk in MOCK_CHUNKS:
        vec = _make_pseudo_vector(chunk["text"])
        vectors.append(
            tpuf.Vector(
                id=chunk["id"],
                vector=vec,
                attributes={
                    "text": chunk["text"],
                    "doc_type": chunk["doc_type"],
                    "department": chunk["department"],
                    "source": chunk["source"],
                    "tag": chunk["tag"],
                },
            )
        )

    try:
        ns.upsert(vectors=vectors, distance_metric="cosine_distance")
        log.info("Upserted %d vectors to Turbopuffer", len(vectors))
        print(f"Turbopuffer seeded: {len(vectors)} chunks in namespace '{settings.turbopuffer_namespace}'")
    except Exception as exc:
        log.error("Turbopuffer seed failed: %s", exc)
        print(f"ERROR: {exc}")
        print("Tip: Set MOCK_VECTOR=true in .env to skip Turbopuffer and use in-memory mock.")


if __name__ == "__main__":
    seed()
