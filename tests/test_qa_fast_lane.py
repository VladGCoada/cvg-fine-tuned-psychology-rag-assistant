from app.retrieval.qa_fast_lane import should_use_qa_fast_lane
from psychology_rag_monolith import RetrievalHit


def test_qa_fast_lane_threshold():
    hits = [RetrievalHit(id="qa1", kind="qa", score=0.9, rank=1, text="Question: q\nAnswer: a")]
    assert should_use_qa_fast_lane(hits, threshold=0.88)
    assert not should_use_qa_fast_lane(hits, threshold=0.95)
