#!/usr/bin/env python3
"""Unit tests for the README snippet tool. Run: python3 -I tools/test_sync_readme.py"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_readme  # noqa: E402


class TestExtract(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def write(self, name, text):
        p = self.dir / name
        p.write_bytes(text.encode("utf-8"))
        return p

    def test_extracts_marked_region(self):
        p = self.write("k.cu", "before\n// [snippet:add]\nint x = 1;\n// [/snippet]\nafter\n")
        self.assertEqual(sync_readme.extract(p, "add"), "int x = 1;")

    def test_markers_themselves_are_not_included(self):
        p = self.write("k.cu", "// [snippet:a]\nline\n// [/snippet]\n")
        self.assertNotIn("snippet", sync_readme.extract(p, "a"))

    def test_missing_snippet_is_an_error(self):
        p = self.write("k.cu", "nothing here\n")
        with self.assertRaises(SystemExit):
            sync_readme.extract(p, "ghost")

    def test_readme_body_is_replaced_with_the_source(self):
        self.write("k.cu", "// [snippet:a]\nreal code\n// [/snippet]\n")
        readme = self.write("README.md",
                            "# t\n\n<!-- snippet: k.cu#a -->\n```cpp\nstale\n```\n")
        out = sync_readme.process(readme)
        self.assertIn("real code", out)
        self.assertNotIn("stale", out)

    def test_language_comes_from_the_extension(self):
        self.write("k.rs", "// [snippet:a]\nfn main() {}\n// [/snippet]\n")
        readme = self.write("README.md", "<!-- snippet: k.rs#a -->\n```\nx\n```\n")
        self.assertIn("```rust\nfn main() {}\n```", sync_readme.process(readme))

    def test_text_outside_the_block_is_untouched(self):
        self.write("k.cu", "// [snippet:a]\ncode\n// [/snippet]\n")
        readme = self.write("README.md", "intro\n\n<!-- snippet: k.cu#a -->\n```cpp\nx\n```\n\noutro\n")
        out = sync_readme.process(readme)
        self.assertTrue(out.startswith("intro"))
        self.assertTrue(out.rstrip().endswith("outro"))

    def test_non_ascii_and_line_endings_survive(self):
        # The real READMEs are full of box-drawing characters; on Windows the
        # default encoding can't read them and the default newline mode would
        # turn every "\n" into "\r\n". Both must round-trip untouched.
        self.write("k.cu", "// [snippet:a]\nx = 1;  // \u2192 arrow\n// [/snippet]\n")
        readme = self.write("README.md", "\u250c\u2500\u2510 box\n\n<!-- snippet: k.cu#a -->\n```cpp\nold\n```\n")
        out = sync_readme.process(readme)
        self.assertIn("x = 1;  // \u2192 arrow", out)
        self.assertTrue(out.startswith("\u250c\u2500\u2510 box\n"))
        sync_readme.write(readme, out)
        self.assertNotIn(b"\r\n", readme.read_bytes())

    def test_crlf_checkout_is_not_reported_stale(self):
        # A Windows checkout may have "\r\n" in sources and READMEs alike.
        self.write("k.cu", "// [snippet:a]\r\ncode\r\n// [/snippet]\r\n")
        readme = self.write("README.md", "<!-- snippet: k.cu#a -->\r\n```cpp\r\ncode\r\n```\r\n")
        self.assertEqual(sync_readme.process(readme), sync_readme.read(readme))


if __name__ == "__main__":
    unittest.main(verbosity=2)
