import json

from app.api.dependencies import build_runtime
from app.core.config import AppSettings


def test_hybrid_retrieval_returns_grounded_hits(tmp_path):
    runtime = build_runtime(AppSettings(sqlite_path=str(tmp_path / "rag.sqlite3"), qa_threshold=0.0))
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text(
        json.dumps({"question": "What is cognitive restructuring?", "answer": "It is a CBT method for evaluating automatic thoughts."}) + "\n",
        encoding="utf-8",
    )
    book_path = tmp_path / "book.jsonl"
    book_path.write_text(
        json.dumps({"title": "CBT Notes", "text": "Cognitive restructuring helps people evaluate automatic thoughts and beliefs. " * 50}) + "\n",
        encoding="utf-8",
    )
    runtime.pipeline.ingest_qa_file(qa_path)
    runtime.pipeline.ingest_book_file(book_path)

    bundle = runtime.retriever.retrieve("How does cognitive restructuring work?", top_k=5)
    assert bundle.fused_hits
    assert bundle.best_qa_score >= 0
    assert bundle.best_book_score >= 0
