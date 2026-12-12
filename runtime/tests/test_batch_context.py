import tempfile
import unittest
from unittest.mock import patch

from seek.policy.context_window import ContextArchive


class BatchContextTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.archive = ContextArchive(root.name)
        self.a = self.archive.put([{"state": ["grip"]}, {"state": ["open"]}])["$read"]
        self.b = self.archive.put({"source": "grasp " * 500, "active": False})["$read"]

    def batch(self, *pages):
        reply = self.archive.read_request(context_reads=list(pages))
        return [row["result"] for row in reply["context_results"]]

    def test_reuse_ends_on_reference_change_or_new_batch(self):
        pages = [dict(context_ref=self.a, limit=1), dict(context_ref=self.a, query="open"),
                 dict(context_ref=self.b, path=["source"], offset=37, limit=1),
                 dict(context_ref=self.b, path=["active"]), dict(context_ref=self.a, offset=1)]
        expected = [self.archive.read(**page) for page in pages]
        with patch.object(self.archive, "get", wraps=self.archive.get) as get:
            self.assertEqual(self.batch(*pages), expected)
            self.assertEqual(self.batch(pages[-1]), expected[-1:])
            self.assertEqual([call.args[0] for call in get.call_args_list],
                             [self.a, self.b, self.a, self.a])

    def test_page_errors_do_not_hide_later_results(self):
        good = dict(context_ref=self.a)
        results = self.batch(good, dict(context_ref=self.a, path=[9]),
                             dict(context_ref=[], offset=-1), dict(context_ref=[]), good)
        self.assertEqual(results[0], self.archive.read(self.a))
        self.assertEqual(results[4], results[0])
        self.assertIn("list index", results[1]["error"])
        self.assertIn("offset", results[2]["error"])
        self.assertIn("SHA256", results[3]["error"])

    def test_failed_load_is_retried_without_reusing_an_earlier_value(self):
        page = dict(context_ref=self.a)
        other = dict(context_ref=self.b)
        values = [self.archive.get(self.a), FileNotFoundError("unavailable"), self.archive.get(self.b)]
        expected = self.archive.read(self.b)
        with patch.object(self.archive, "get", side_effect=values):
            rows = self.batch(page, other, other, other)
        self.assertEqual(rows[1], dict(error="unavailable", executed=False))
        self.assertEqual(rows[2:], [expected, expected])

    def test_overlapping_results_are_independent(self):
        page = dict(context_ref=self.a)
        first, second = self.batch(page, page)
        first["records"][0]["value"]["state"].append("changed")
        self.assertEqual(second, self.archive.read(self.a))
