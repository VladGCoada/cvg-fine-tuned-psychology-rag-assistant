import json

from app.core.config import AppSettings
from app.api.dependencies import build_runtime


def test_ingests_chat_messages_and_book_records(tmp_path):
    settings = AppSettings(sqlite_path=str(tmp_path / "rag.sqlite3"))
    runtime = build_runtime(settings)

    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "What is validation in DBT?"},
                    {"role": "assistant", "content": "Validation communicates that a response is understandable in context."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert runtime.pipeline.ingest_qa_file(qa_path) == 1

    book_path = tmp_path / "books.jsonl"
    book_path.write_text(
        json.dumps(
            {
                "title": "Tiny CBT Book",
                "text": "Cognitive restructuring examines automatic thoughts. " * 80,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert runtime.pipeline.ingest_book_file(book_path) > 0
    assert runtime.store.count_qa_pairs() == 1
    assert runtime.store.count_chunks() > 0
