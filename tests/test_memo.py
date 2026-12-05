"""Tests that need no model download (run: python -m pytest -q).

The last test runs the whole pipeline end to end with a tiny offline model."""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memo.common import DATA, OUT, is_correct, normalise, read_jsonl  # noqa: E402
from memo import generate_qa  # noqa: E402
from memo.train_memory import length_bucketed  # noqa: E402


def test_normalise_and_scoring():
    assert normalise("Kestrel-7, 1,200 units!") == " kestrel 7 1200 units "
    assert is_correct("They recalled 1200 drones.", ["1,200"])
    assert is_correct("The Heron 2", ["Heron-2"])
    assert not is_correct("100 degrees", ["0"])          # whole-token match, not substring of 100
    assert is_correct("0 degrees Celsius", ["0"])


def test_eval_set_shape():
    qs = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"]
    by = {}
    for q in qs:
        by[q["type"]] = by.get(q["type"], 0) + 1
        assert q["answers"], q["id"]
    assert by == {"single": 10, "multi": 9, "entity": 5, "general": 8}


def test_qa_generation_five_steps_and_no_leak():
    generate_qa.main([])
    rows = read_jsonl(OUT / "train_qa.jsonl")
    stats = json.loads((OUT / "train_qa.stats.json").read_text(encoding="utf-8"))
    assert stats["facts"] == 35 and stats["kept"] == len(rows) == 231
    steps = {r["step"] for r in rows}
    assert {"1_direct", "1_indirect", "2_consolidated", "4_entity", "5_crossdoc"} <= steps
    eval_qs = {normalise(q["q"]) for q in json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"]}
    assert not any(normalise(r["q"]) in eval_qs for r in rows), "an evaluation question leaked into training"
    assert all("{" not in r["q"] for r in rows)


def test_noisy_generation_adds_distractor_facts():
    generate_qa.main(["--with-distractors"])
    noisy = read_jsonl(OUT / "train_qa_noisy.jsonl")
    assert len(noisy) > 231
    assert any("Zephyrion" in r["a"] for r in noisy)


def test_length_bucketing_keeps_every_example_once():
    data = [([0] * random.Random(i).randint(5, 150), [0]) for i in range(231)]
    batches = length_bucketed(data, 8, random.Random(0))
    flat = [x for b in batches for x in b]
    assert len(flat) == 231 and all(len(b) <= 8 for b in batches)


def test_retrieval_diagnostic_matches_study():
    from memo.evaluate import retrieval_recall
    from memo.pipeline import Retriever
    qs = [q for q in json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"] if q["type"] != "general"]
    clean, noisy = retrieval_recall(Retriever(False), qs, 3), retrieval_recall(Retriever(True), qs, 3)
    assert clean["single"] == 100.0 and clean["multi"] == 55.6
    assert noisy["multi"] == 44.4


def test_end_to_end_smoke():
    r = subprocess.run([sys.executable, "run_all.py", "--smoke", "--executive", "same", "--quick", "1",
                        "--epochs", "1", "--noise-study"], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))["results"]
    for m in ("closed_book", "rag", "memory_direct", "memo", "hybrid", "rag_noisy", "memo_noisy", "forgetting"):
        assert m in res, m
