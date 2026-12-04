import tempfile
import unittest
from pathlib import Path

from benchmark.review import ReviewState, ValidationError

REGION = {"region_id": "synthetic", "kind": "formula", "input_sha256": "ab" * 32}
FORM = {"region_id": "synthetic", "revision": 0, "status": "confirmed",
        "reviewer": "test-only", "reference_text": "3.5÷2", "text_confirmed": True}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "decisions.json"
        self.regions = {"synthetic": REGION}

    def state(self, regions=None):
        return ReviewState(self.path, "synthetic", regions or self.regions)

    def test_save_and_reopen_without_touching_inputs(self):
        store = self.state()
        self.assertEqual(store.progress()["pending"], 1)
        store.save(FORM)
        saved = self.state().records["synthetic"]
        self.assertEqual(saved["reference_text"], "3.5÷2")
        self.assertIsNotNone(saved["reviewed_at"])
        self.assertEqual(self.state().eligible()[0]["scope_status"], "confirmed")

    def test_revision_conflict_preserves_earlier_decision(self):
        first, second = self.state(), self.state()
        first.save(FORM)
        with self.assertRaisesRegex(ValidationError, "其他窗口"):
            second.save({**FORM, "reference_text": "4"})
        self.assertEqual(self.state().records["synthetic"]["reference_text"], "3.5÷2")

    def test_pending_text_and_excluded_region_cannot_enter_gold(self):
        store = self.state()
        store.save({**FORM, "text_confirmed": False})
        self.assertEqual(store.eligible(), [])
        with self.assertRaises(ValidationError):
            store.export()
        store.save({**FORM, "revision":1, "status": "ambiguous", "note": "synthetic", "text_confirmed": False})
        self.assertEqual(store.export()["annotations"], [])
        self.assertEqual(store.progress()["ambiguous"], 1)

    def test_revision_requires_reason_and_blocks_export(self):
        store = self.state()
        with self.assertRaises(ValidationError):
            store.save({**FORM, "status": "needs_revision"})
        store.save({**FORM, "status": "needs_revision", "note": "synthetic boundary"})
        with self.assertRaises(ValidationError):
            store.export()

    def test_table_scope_requires_structure(self):
        store = self.state({"synthetic": {**REGION, "kind": "table_cell"}})
        with self.assertRaises(ValidationError):
            store.save(FORM)
        store.save({**FORM, "table": {"parent": "table-x", "row": 1, "column": 2, "rowspan": 1, "colspan": 2}})
        self.assertEqual(store.records["synthetic"]["table"]["colspan"], 2)

    def test_open_rejects_mismatched_hash(self):
        self.state().save(FORM)
        with self.assertRaises(ValidationError):
            self.state({"synthetic": {**REGION, "input_sha256": "98" * 32}})
