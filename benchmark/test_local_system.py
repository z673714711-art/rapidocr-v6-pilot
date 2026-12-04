import tempfile
import unittest
from pathlib import Path
from benchmark.local_system import assemble, clip_box, save_correction


class LocalSystemTests(unittest.TestCase):
    def test_clip_box_respects_upright_pixels(self):
        self.assertEqual(clip_box([[-4, 5], [81, 110]], (80, 100)), [0, 5, 80, 100])
        self.assertIsNone(clip_box([[200, 5], [201, 9]], (80, 100)))

    def test_grouping_keeps_raw_text_and_flags_math(self):
        stage = {"model":"v6-small","versions":{"rapidocr":"example"},"inference_ms":40,
                 "raw_text":"1. Compare\n0.5÷2 ○ 1","lines":[
                     {"text":"1. Compare","confidence":0.93,"polygon":[[5,10],[70,16]]},
                     {"text":"0.5÷2 ○ 1","confidence":0.96,"polygon":[[10,22],[94,27]]}]}
        result = assemble("synthetic","a"*64,(100,120),[stage],[])
        self.assertEqual(result["raw_text"],stage["raw_text"])
        self.assertEqual(len(result["questions"]),1)
        self.assertTrue(result["formula_candidates"][0]["requires_review"])
        self.assertEqual(result["formula_candidates"][0]["raw_text"],"0.5÷2 ○ 1")

    def test_corrections_do_not_overwrite_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"result.json").write_text('{"regions":[{"region_id":"r1","raw_text":"a"}]}',encoding="utf-8")
            save_correction(path,"r1","b","example")
            self.assertEqual((path/"result.json").read_text(encoding="utf-8"),
                             '{"regions":[{"region_id":"r1","raw_text":"a"}]}')
            self.assertTrue((path/"corrections.jsonl").is_file())
            with self.assertRaises(ValueError):
                save_correction(path,"unknown","x","example")
