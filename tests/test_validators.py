"""Unit tests for deterministic Python validators."""

from src.schemas import DeterministicConstraints
from src.validators import evaluate_deterministic


def test_deterministic_all_pass():
    constraints = DeterministicConstraints(
        require_json=True,
        required_keys=["sentiment", "summary"],
        max_words=15,
        forbidden_substrings=["sorry", "cannot"],
    )
    res = evaluate_deterministic(
        '{"sentiment": "positive", "summary": "Great battery life."}',
        constraints,
    )
    assert res.passed_json is True
    assert res.passed_keys is True
    assert res.passed_length is True
    assert res.passed_forbidden is True
    assert res.failed_checks == []
    assert res.score == 40.0


def test_deterministic_json_fence_fails_strict_json():
    constraints = DeterministicConstraints(
        require_json=True,
        required_keys=["sentiment"],
    )
    res = evaluate_deterministic(
        '```json\n{"sentiment": "positive"}\n```',
        constraints,
    )
    assert res.passed_json is False
    assert res.passed_keys is False
    assert res.score == 0.0


def test_deterministic_partial_failures_and_case_insensitive_forbidden():
    constraints = DeterministicConstraints(
        require_json=True,
        required_keys=["sentiment", "summary"],
        max_words=3,
        forbidden_substrings=["Sorry"],
    )
    # Valid JSON (pass), has keys (pass), 5 words > 3 (fail), contains "sorry" (fail)
    res = evaluate_deterministic(
        '{"sentiment": "ok", "summary": "SORRY friend"}',
        constraints,
    )
    assert res.passed_json is True
    assert res.passed_keys is True
    assert res.passed_length is False
    assert res.passed_forbidden is False
    assert res.matched_forbidden == ["Sorry"]
    assert res.score == 20.0


def test_deterministic_empty_output_scores_zero():
    constraints = DeterministicConstraints()
    res = evaluate_deterministic("   \n\t ", constraints)
    assert res.score == 0.0
    assert res.failed_checks == ["Output is empty"]


def test_deterministic_no_constraints_non_empty_gets_full_weight():
    constraints = DeterministicConstraints()
    res = evaluate_deterministic("A clear, helpful response.", constraints)
    assert res.score == 40.0
