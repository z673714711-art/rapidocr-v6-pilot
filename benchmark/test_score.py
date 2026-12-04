import copy
import unittest

from benchmark.score import score_run

HASH = "ba" * 32
STAMP = "2026-12-03T12:00:00+08:00"


def row(key, kind="formula", text="2.5÷5", status="completed"):
    return dict(region_id=key, kind=kind, input_sha256=HASH, status=status,
                raw_text=text, inference_ms=20)


def signed(key, kind="formula", text="2.5÷5"):
    return dict(region_id=key, kind=kind, input_sha256=HASH, review_source="human",
                text_status="confirmed", scope_status="confirmed", reviewer="example",
                reviewed_at=STAMP, reference_text=text)


def run(rows):
    return dict(schema_version=1, dataset_id="synthetic", run_id="test",
                planned_region_ids=[x["region_id"] for x in rows], results=rows)


def gold(rows):
    return dict(schema_version=1, dataset_id="synthetic", annotations=rows)


class ScoreTests(unittest.TestCase):
    def test_only_human_confirmed_scope_is_eligible(self):
        entries = [signed(key) for key in "abcd"]
        entries[1]["scope_status"] = "pending"
        entries[2]["review_source"] = "ai"
        entries[3]["reviewed_at"] = "2026-12-03"
        score = score_run(run([row(key) for key in "abcd"]), gold(entries))
        self.assertEqual(score["coverage"]["scored"], 1)
        self.assertEqual(score["formula_exact_match"]["denominator"], 1)

    def test_semantic_symbol_edits_and_exact_match(self):
        results = [row("a", text="2.5+5"), row("b")]
        score = score_run(run(results), gold([signed("a"), signed("b")]))
        self.assertEqual(score["cer"], dict(numerator=1, denominator=10, rate=0.1))
        self.assertEqual(score["critical_symbol_error"]["numerator"], 1)
        self.assertEqual(score["critical_symbol_error"]["denominator"], 4)
        self.assertEqual(score["formula_exact_match"]["rate"], 0.5)

    def test_failure_and_empty_are_distinct(self):
        results = [row("a", text=None, status="failed"), row("b", text="", status="empty")]
        results[0]["failure_reason"] = "synthetic timeout"
        score = score_run(run(results), gold([signed("a"), signed("b")]))
        self.assertEqual(score["coverage"]["eligible"], 2)
        self.assertEqual(score["coverage"]["scored"], 1)
        self.assertEqual(score["status_counts"]["failed"], 1)
        self.assertEqual(score["cer"]["rate"], 1.0)

    def test_input_mismatch_missing_and_duplicate_rows_are_rejected(self):
        good_run = run([row("a")])
        reference = signed("a")
        reference["input_sha256"] = "12" * 32
        with self.assertRaises(ValueError):
            score_run(good_run, gold([reference]))
        for results in ([], [row("a"), row("a")]):
            broken = copy.deepcopy(good_run)
            broken["results"] = results
            with self.assertRaises(ValueError):
                score_run(broken, gold([]))

    def test_question_completeness_has_independent_human_denominator(self):
        results = [row("a", "question"), row("b", "question"), row("c", "question")]
        results[0].update(question_complete=False,
                          completeness_review=dict(source="human", reviewer="example", reviewed_at=STAMP))
        results[1]["question_complete"] = True
        score = score_run(run(results), gold([]))
        self.assertIsNone(score["cer"]["rate"])
        self.assertEqual(score["question_completeness"]["rate"], 0.0)
        self.assertEqual(score["question_completeness"]["denominator"], 1)
        self.assertEqual(score["question_completeness"]["pending"], 2)
        self.assertEqual(score["inference_ms"]["total"], 60)

    def test_unicode_combining_marks_and_spacing(self):
        entry = signed("a", text="é 1\u0307")
        score = score_run(run([row("a", text="e\u0301 1\u0307")]), gold([entry]))
        self.assertEqual(score["formula_exact_match"]["rate"], 1.0)
        mismatch = score_run(run([row("a", text="é1")]), gold([entry]))
        self.assertEqual(mismatch["critical_symbol_error"]["numerator"], 1)
        self.assertEqual(mismatch["formula_exact_match"]["rate"], 0.0)
