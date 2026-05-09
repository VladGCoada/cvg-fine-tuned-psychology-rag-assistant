from app.retrieval.citations import CitationBuilder
from psychology_rag_monolith import RetrievalHit


def test_citation_builder_formats_sources():
    hit = RetrievalHit(
        id="chunk1",
        kind="chunk",
        score=0.5,
        rank=1,
        text="A useful grounded passage.",
        title="A Therapy Book",
        author="A. Author",
        page_start=10,
        page_end=11,
    )
    citations = CitationBuilder().build([hit])
    assert citations[0]["index"] == 1
    assert "A Therapy Book" in citations[0]["label"]
