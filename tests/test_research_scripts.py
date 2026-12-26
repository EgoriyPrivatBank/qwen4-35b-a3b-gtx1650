import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench  # noqa: E402
import quality_summary  # noqa: E402
import score_quality  # noqa: E402
import unify_quality_scores  # noqa: E402
import verify_repo  # noqa: E402


class JsonMetricTests(unittest.TestCase):
    def test_bare_direct_embedded_are_distinct(self):
        self.assertIsNotNone(score_quality.extract_json('{"ok": true}', allow_fence=False))
        fenced = '```json\n{"ok": true}\n```'
        self.assertIsNone(score_quality.extract_json(fenced, allow_fence=False))
        self.assertIsNotNone(score_quality.extract_json(fenced))
        prose = 'Вот результат: {"ok": true}'
        self.assertIsNone(score_quality.extract_json(prose))
        self.assertIsNotNone(score_quality.extract_json(prose, embedded=True))

    def test_json_counts_use_all_three_metrics(self):
        raw = [
            {"kind": "orchestration", "content": '{"a": 1}'},
            {"kind": "orchestration", "content": '```json\n{"a": 1}\n```'},
            {"kind": "orchestration", "content": 'Ответ: {"a": 1}'},
            {"kind": "prompt", "content": "not counted"},
        ]
        self.assertEqual(
            quality_summary.json_counts(raw),
            {"bare": 1, "direct": 2, "embedded": 3, "total": 3},
        )


class CacheMedianTest(unittest.TestCase):
    def test_median_ignores_none(self):
        self.assertEqual(bench.median([None, 4, 6]), 5)

    def test_unified_cap(self):
        self.assertEqual(unify_quality_scores.capped_total({"total": 8}, "length"), 6)
        self.assertEqual(unify_quality_scores.capped_total({"total": 5}, "length"), 5)
        self.assertEqual(unify_quality_scores.capped_total({"total": 8}, "stop"), 8)


class PrivacyTests(unittest.TestCase):
    def test_whitelisted_synthetic_ip_is_allowed(self):
        errors = []
        verify_repo.scan("x.md", "client 192.168.1.45", {"192.168.1.45": "synthetic"}, errors)
        self.assertEqual(errors, [])

    def test_other_private_ip_is_flagged(self):
        errors = []
        ip = "192.168." + "1.99"
        verify_repo.scan("x.md", f"client {ip}", {}, errors)
        self.assertTrue(any("private IP" in e for e in errors))

    def test_home_path_and_username_are_flagged(self):
        errors = []
        home_path = "/home" + "/" + "someone/file"
        verify_repo.scan("x.md", home_path + " " + verify_repo.USERNAME, {}, errors)
        self.assertTrue(any("absolute /home path" in e for e in errors))
        self.assertTrue(any("local username" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
