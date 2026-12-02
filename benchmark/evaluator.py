"""TypoPilot Automated Benchmark Evaluator.

Universal benchmark tool for evaluating word-level spelling accuracy and sentence-level
grammar correction. Supports Peter Norvig format (.txt), JSON, CSV, and TSV datasets.
"""

from __future__ import annotations

import argparse
import csv
import re
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from config import TypoPilotConfig
from nlp.sentence_corrector import SentenceCorrector
from nlp.spell_checker import SpellChecker
from nlp.style_transfer import StyleTransferEngine


def parse_dataset_file(file_path: Path, kind: str | None = None) -> Tuple[str, List[Dict]]:
    """Load a validated set of word, sentence, or tone pairs."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    field_groups = {
        "word": (("misspelled", "typo", "error"), ("correct", "word", "target")),
        "sentence": (("input", "sentence", "original"), ("expected", "correct", "corrected")),
    }

    if suffix == ".json":
        with path.open(encoding="utf-8-sig") as file:
            data = json.load(file)
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise ValueError("JSON dataset must contain an array of objects")
        if kind is None:
            kind = "sentence" if data and any(key in data[0] for key in field_groups["sentence"][0]) else "word"
            if kind == "sentence" and "tone" in path.stem.lower():
                kind = "tone"
        fields = field_groups["word" if kind == "word" else "sentence"]
        if kind != "word":
            fields = tuple(group + extra for group, extra in zip(fields, field_groups["word"]))
        pairs = [
            tuple(next((row[name] for name in group if name in row), None) for group in fields)
            for row in data
        ]
    elif suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as file:
            pairs = [tuple(row) for row in csv.reader(file, delimiter="," if suffix == ".csv" else "	") if row]
        if pairs:
            header = tuple(cell.strip().lower() for cell in pairs[0])
            for header_kind, fields in field_groups.items():
                if len(header) == 2 and header[0] in fields[0] and header[1] in fields[1]:
                    kind = kind or header_kind
                    pairs.pop(0)
                    break
    else:
        lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        norvig_pattern = re.compile(r"([^:\s]+):\s+(\S.*)")
        if lines and all(norvig_pattern.fullmatch(line) for line in lines):
            pairs = []
            for line in lines:
                correct, _, typos = line.partition(":")
                pairs.extend((typo, correct) for typo in typos.split())
            kind = kind or "word"
        else:
            pairs = [tuple(line.split()) for line in lines]
            kind = kind or "word"

    for index, pair in enumerate(pairs, 1):
        if len(pair) != 2 or any(not isinstance(value, str) or not value.strip() for value in pair):
            raise ValueError(f"Invalid pair at data row {index} in {path.name}")
    if not pairs:
        raise ValueError(f"Dataset is empty: {path.name}")
    if kind is None:
        kind = "sentence" if any(len(value.split()) > 1 for pair in pairs for value in pair) else "word"
    keys = ("misspelled", "correct") if kind == "word" else ("input", "expected")
    return kind, [dict(zip(keys, (value.strip() for value in pair))) for pair in pairs]


def evaluate_words(spell_checker: SpellChecker, items: List[Dict], dataset_name: str = "Custom") -> Dict[str, float]:
    """Evaluates word-level spelling suggestions on test items."""
    total = len(items)
    if total == 0:
        print("[!] No items found to evaluate.")
        return {}

    top1 = 0
    top3 = 0
    top5 = 0
    skipped_known_words = 0
    latencies = []

    print(f"\n[+] Running Word Spelling Benchmark: {dataset_name} ({total} test cases)...")

    for idx, item in enumerate(items, 1):
        misspelled = item["misspelled"]
        target = item["correct"].lower()

        t0 = time.perf_counter()
        if spell_checker.is_correct(misspelled):
            suggestions = [misspelled]
            skipped_known_words += misspelled.lower() != target
        else:
            suggestions = spell_checker.get_suggestions(misspelled, max_suggestions=5)
        t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)
        sug_lower = [s.lower() for s in suggestions]

        if sug_lower and sug_lower[0] == target:
            top1 += 1
        if target in sug_lower[:3]:
            top3 += 1
        if target in sug_lower[:5]:
            top5 += 1

        # Periodic progress update for large datasets
        if idx % 100 == 0 or idx == total:
            sys.stdout.write(f"\r    Processed: {idx}/{total} words (Top-1 so far: {top1/idx*100:.1f}%)")
            sys.stdout.flush()

    print()

    top1_acc = (top1 / total) * 100.0
    top3_acc = (top3 / total) * 100.0
    top5_acc = (top5 / total) * 100.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print("\n" + "=" * 65)
    print(f"       WORD SPELLING RESULTS: {dataset_name.upper()}")
    print("=" * 65)
    print(f" Total Test Cases Evaluated:       {total}")
    print(f" Top-1 Accuracy (1st suggestion):  {top1_acc:.2f}%  ({top1}/{total})")
    print(f" Top-3 Recall (In Top 3):          {top3_acc:.2f}%  ({top3}/{total})")
    print(f" Top-5 Recall (In Top 5):          {top5_acc:.2f}%  ({top5}/{total})")
    print(f" Known words left unchanged:      {skipped_known_words}")
    print(f" Average Speed:                    {avg_latency:.2f} ms / word")
    print("=" * 65)

    return {
        "total": total, "top1": top1_acc, "top3": top3_acc, "top5": top5_acc,
        "latency": avg_latency, "skipped_known_words": skipped_known_words,
    }


def evaluate_sentences(corrector: SentenceCorrector, items: List[Dict], dataset_name: str = "Custom") -> Dict[str, float]:
    """Evaluates sentence-level grammar correction on test items."""
    total = len(items)
    if total == 0:
        print("[!] No sentence items found to evaluate.")
        return {}

    exact_matches = 0
    latencies = []

    print(f"\n[+] Running Sentence Grammar Benchmark: {dataset_name} ({total} test cases)...")

    for idx, item in enumerate(items, 1):
        inp = item["input"]
        expected = item["expected"]

        t0 = time.perf_counter()
        actual = corrector.correct_text(inp)
        t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)

        # Normalize comparison
        if actual.strip().rstrip(".!?").lower() == expected.strip().rstrip(".!?").lower():
            exact_matches += 1

        if idx % 20 == 0 or idx == total:
            sys.stdout.write(f"\r    Processed: {idx}/{total} sentences (Accuracy: {exact_matches/idx*100:.1f}%)")
            sys.stdout.flush()

    print()

    acc = (exact_matches / total) * 100.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print("\n" + "=" * 65)
    print(f"     SENTENCE GRAMMAR RESULTS: {dataset_name.upper()}")
    print("=" * 65)
    print(f" Total Sentences Evaluated:        {total}")
    print(f" Normalized Match:                  {acc:.2f}%  ({exact_matches}/{total})")
    print(f" Average Processing Speed:         {avg_latency:.2f} ms / sentence")
    print("=" * 65)

    return {"total": total, "accuracy": acc, "latency": avg_latency}


def evaluate_tone_transfer(style_transfer: StyleTransferEngine, items: List[Dict], dataset_name: str = "Custom") -> Dict[str, float]:
    """Evaluates tone and style transfer rewriting on test items."""
    total = len(items)
    if total == 0:
        print("[!] No tone items found to evaluate.")
        return {}

    exact_matches = 0
    latencies = []

    print(f"\n[+] Running Professional Tone Benchmark: {dataset_name} ({total} test cases)...")

    for idx, item in enumerate(items, 1):
        inp = item["input"]
        expected = item["expected"]

        t0 = time.perf_counter()
        actual = style_transfer.transfer_tone(inp)
        t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)

        # Normalize comparison
        if actual.strip().rstrip(".!?").lower() == expected.strip().rstrip(".!?").lower():
            exact_matches += 1

        if idx % 5 == 0 or idx == total:
            sys.stdout.write(f"\r    Processed: {idx}/{total} tone transfers (Accuracy: {exact_matches/idx*100:.1f}%)")
            sys.stdout.flush()

    print()

    acc = (exact_matches / total) * 100.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print("\n" + "=" * 65)
    print(f"     PROFESSIONAL TONE RESULTS: {dataset_name.upper()}")
    print("=" * 65)
    print(f" Total Samples Evaluated:          {total}")
    print(f" Normalized Match:                  {acc:.2f}%  ({exact_matches}/{total})")
    print(f" Average Processing Speed:         {avg_latency:.2f} ms / sentence")
    print("=" * 65)

    return {"total": total, "accuracy": acc, "latency": avg_latency}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate TypoPilot against bundled or custom datasets.")
    parser.add_argument("dataset", nargs="?", help="suite number (1–5) or a dataset path")
    parser.add_argument("--kind", choices=("word", "sentence", "tone"), help="override a custom dataset's inferred type")
    parser.add_argument("--neural", action="store_true", help="load pretrained models before timing")
    args = parser.parse_args(argv)

    choice = args.dataset
    if choice is None and sys.stdin.isatty():
        print("1: Norvig 1 | 2: Norvig 2 | 3: Standard | 4: Combined | 5: Tone")
        try:
            choice = input("Choose a suite or enter a path [3]: ").strip().strip('"')
        except EOFError:
            pass
    choice = choice or "3"
    base_dir = Path(__file__).resolve().parent
    standard = [("word_testset.json", "word"), ("sentence_testset.json", "sentence"), ("tone_testset.json", "tone")]
    suites = {
        "1": [("norvig_testset1.txt", "word")],
        "2": [("norvig_testset2.txt", "word")],
        "3": standard,
        "4": [("norvig_testset1.txt", "word"), ("norvig_testset2.txt", "word"), *standard],
        "5": [("tone_testset.json", "tone")],
    }
    files = [(base_dir / name, kind) for name, kind in suites[choice]] if choice in suites else [(Path(choice), args.kind)]
    try:
        datasets = [(path.name, *parse_dataset_file(path, kind)) for path, kind in files]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    cfg = TypoPilotConfig(sentence_correction_enabled=args.neural, tone_correction_enabled=args.neural)
    kinds = {kind for _, kind, _ in datasets}
    spell_checker = SpellChecker(cfg) if kinds & {"word", "sentence"} else None
    corrector = SentenceCorrector(cfg, spell_checker) if "sentence" in kinds else None
    style_transfer = StyleTransferEngine(cfg) if "tone" in kinds else None
    if args.neural:
        for engine in (corrector and corrector.neural_engine, style_transfer and style_transfer.neural_transfer):
            if engine is not None and not engine.load_model():
                parser.error(f"Could not load the requested neural model: {engine.model_name}")

    print(f"TypoPilot benchmark mode: {'pretrained models' if args.neural else 'local rules'}")
    if choice == "4":
        combined = [item for _, kind, items in datasets if kind == "word" for item in items]
        evaluate_words(spell_checker, combined, "Combined Word Sets")
        datasets = [(name, kind, items) for name, kind, items in datasets if kind != "word"]
    for name, kind, items in datasets:
        if kind == "word":
            evaluate_words(spell_checker, items, name)
        elif kind == "sentence":
            evaluate_sentences(corrector, items, name)
        else:
            evaluate_tone_transfer(style_transfer, items, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
