"""
run.py - Check when the agent answers and when it hands over, using real Gemini embeddings.
Usage: python -m evaluation.run

questions.json has questions the knowledge base can answer and questions it cannot.
The threshold is chosen on the "tune" half; judge it by the "test" half.
"""

import json
import tempfile
from pathlib import Path

from src.config import CONFIDENCE_THRESHOLD
from src.rag_pipeline import LocalRAGPipeline


def main():
    questions = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        pipeline = LocalRAGPipeline(db_dir=folder)
        pipeline.ingest_all_documents()
        rows = [(q, pipeline.retrieve_context(q["question"])) for group in questions.values() for q in group]

    for split in ("tune", "test"):
        known = [(q, r) for q, r in rows if q["split"] == split and "evidence" in q]
        unknown = [r for q, r in rows if q["split"] == split and "evidence" not in q]
        found = sum(any(q["evidence"] in c["text"] for c in r) for q, r in known)
        print(f"{split}: correct passage in the top 3 for {found}/{len(known)} questions")
        for threshold in (0.40, CONFIDENCE_THRESHOLD):
            caught = sum(r[0]["score"] < threshold for r in unknown)
            wrong = sum(r[0]["score"] < threshold for _, r in known)
            print(f"  threshold {threshold}: {caught}/{len(unknown)} unknown questions handed over, "
                  f"{wrong}/{len(known)} known questions handed over by mistake")


if __name__ == "__main__":
    main()
