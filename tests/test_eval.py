"""Unit tests for evaluation dataset schema, judge JSON parsing, and retrieval metrics."""

from pathlib import Path

from eval.run_eval import (
    _check_citations_valid,
    _compute_recall_and_mrr,
    _parse_judge_json,
    _percentile,
    load_dataset,
)
from src.schemas import Citation, QueryResponse


def test_golden_dataset_validates_all_categories() -> None:
    cases = load_dataset(Path("eval/golden_dataset.json"))
    assert len(cases) >= 6
    categories = {c.category for c in cases}
    expected = {"exact_fact", "version_conflict", "multi_turn", "refusal", "prompt_injection"}
    assert expected <= categories


def test_parse_judge_json_handles_markdown_fences() -> None:
    fenced = '```json\n{"reason": "ok", "faithfulness": 0.9, "answer_relevance": 1.0}\n```'
    parsed = _parse_judge_json(fenced)
    assert parsed is not None
    assert parsed.faithfulness == 0.9
    assert parsed.answer_relevance == 1.0
    assert _parse_judge_json("not json at all") is None


def test_recall_mrr_percentile_and_citation_check() -> None:
    rec, mrr = _compute_recall_and_mrr(["d1", "d2", "d3"], ["d2"])
    assert rec == 1.0
    assert mrr == 0.5
    assert _percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0

    valid_resp = QueryResponse(
        trace_id="t1",
        answer="Факт [1].",
        citations=[
            Citation(
                index=1,
                doc_id="d1",
                source="s.md",
                doc_type="md",
                snippet="...",
                rrf_score=0.02,
                rerank_score=0.9,
            )
        ],
        refused=False,
    )
    assert _check_citations_valid(valid_resp) is True

    bad_resp = valid_resp.model_copy(
        update={"validation_warnings": ["Удалены несуществующие сноски [9] (доступно: 1)."]}
    )
    assert _check_citations_valid(bad_resp) is False
