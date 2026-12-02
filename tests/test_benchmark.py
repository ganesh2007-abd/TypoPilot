"""Regression cases for benchmark inputs."""

import pytest
from types import SimpleNamespace

from benchmark.evaluator import evaluate_words, parse_dataset_file


def test_csv_headers_and_colons_in_short_sentences(tmp_path):
    path = tmp_path / "custom.csv"
    path.write_text('input,expected\n"He go","He goes"\n"Time: noon","It is noon"\n')
    assert parse_dataset_file(path) == ("sentence", [
        {"input": "He go", "expected": "He goes"},
        {"input": "Time: noon", "expected": "It is noon"},
    ])


def test_invalid_json_rows_are_reported(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text('[{"input": "He go", "expected": "He goes"},{ "input": "broken"}]')
    with pytest.raises(ValueError, match="data row 2"):
        parse_dataset_file(path)


def test_word_benchmark_does_not_credit_corrections_the_app_skips():
    checker = SimpleNamespace(is_correct=lambda word: word == "form", get_suggestions=lambda *args, **kw: ["from"])
    results = evaluate_words(checker, [{"misspelled": "form", "correct": "from"}])
    assert results["top1"] == 0
    assert results["skipped_known_words"] == 1
