import tempfile
import unittest
from pathlib import Path

from benchmark.revise import native_shapes, reference_draft
from benchmark.review import ReviewState, ValidationError

class RevisionTests(unittest.TestCase):
    def test_native_coordinates_follow_exif_upright_page(self):
        native, box = native_shapes([[(10, 10), (31, 11), (30, 42), (10, 42)]], (100, 100), (300, 300))
        self.assertEqual(native[0][1], (93, 33))
        self.assertEqual(box, [30, 30, 93, 126])

    def test_rectangle_must_stay_on_image(self):
        with self.assertRaises(ValueError):
            native_shapes([[(-1, 0), (20, 0), (20, 20)]], (100, 100), (300, 300))

    def test_changed_crop_does_not_inherit_human_signoff(self):
        old = {"reference_text": "1.5÷2", "review_source": "human",
               "text_status": "confirmed", "scope_status": "confirmed",
               "reviewer": "synthetic", "reviewed_at": "2026-01-01T00:00:00+08:00"}
        details = {"region_id":"example", "kind":"formula","input_sha256":"12"*32}
        draft = reference_draft(details, old, {"draft": ""}, "revised")
        self.assertEqual(draft["text_status"], "pending")
        self.assertEqual(draft["reference_text"], "")
        self.assertIsNone(draft["reviewer"])

    def test_excluded_evidence_cannot_be_signed_for_scoring(self):
        item = {"region_id": "example", "kind": "formula", "input_sha256": "ab"*32,
                "revision_action": "excluded"}
        form = {"region_id": "example", "revision": 0, "reviewer": "synthetic",
                "status": "confirmed", "reference_text": "1÷2", "text_confirmed": True}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.json"
            store = ReviewState(path, "pilot-v2", {"example": item})
            with self.assertRaises(ValidationError):
                store.save(form)
            store.save({**form, "status": "not_a_valid_sample", "note": "synthetic reason"})
            reopened = ReviewState(path, "pilot-v2", {"example": item})
            self.assertEqual(reopened.progress()["not_a_valid_sample"], 1)
            self.assertEqual(reopened.export()["annotations"], [])
