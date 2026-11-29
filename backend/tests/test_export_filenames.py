"""Downloads must work whatever the dataset is called, in any script, and never allow header injection."""
import os
import sys
import unittest
from urllib.parse import unquote

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import pandas as pd  # noqa: E402

from app.datasets.exporter import export_dataframe_to_stream  # noqa: E402

DF = pd.DataFrame({"a": [1, 2]})


def header(name, fmt="csv"):
    return export_dataframe_to_stream(df=DF, export_format=fmt, filename=name).headers["content-disposition"]


class TestExportFilenames(unittest.TestCase):
    def test_ordinary_names_are_unchanged(self):
        self.assertIn('filename="normal_name.csv"', header("normal name"))
        self.assertIn('filename="sales.xlsx"', header("sales", "xlsx"))

    def test_non_latin_names_no_longer_crash_and_keep_the_real_name(self):
        for name in ("बिक्री डेटा", "日本語データ", "données_été", "Ünïcode"):
            for fmt in ("csv", "xlsx", "json"):
                with self.subTest(name=name, fmt=fmt):
                    h = header(name, fmt)  # used to raise UnicodeEncodeError
                    h.encode("latin-1")  # a legal HTTP header value
                    self.assertIn("filename*=UTF-8''", h)
                    real = unquote(h.split("filename*=UTF-8''")[1])
                    self.assertTrue(real.endswith("." + ("xlsx" if fmt == "xlsx" else fmt)))
                    self.assertIn(name.replace(" ", "_"), real)

    def test_a_name_with_no_ascii_at_all_gets_a_readable_fallback(self):
        self.assertIn('filename="dataset_export.csv"', header("日本語データ"))

    def test_hostile_names_cannot_inject_headers_or_escape_the_folder(self):
        for name in ('x"; filename="y', "line1\r\nSet-Cookie: pwn=1", "../../etc/passwd", "a/b\\c", ""):
            with self.subTest(name):
                h = header(name)
                self.assertNotIn("\r", h)
                self.assertNotIn("\n", h)
                self.assertEqual(h.count('filename="'), 1)  # exactly one fallback filename
                fallback = h.split('filename="')[1].split('"')[0]
                self.assertNotIn("/", fallback)
                self.assertNotIn("\\", fallback)

    def test_unsupported_format_still_raises(self):
        with self.assertRaises(ValueError):
            header("x", "exe")


if __name__ == "__main__":
    unittest.main()
