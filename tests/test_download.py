"""Einingstestar for Digitalarkivet og:image-nedlastaren."""

from __future__ import annotations

import unittest

from py_scripts.census1920.download import (
    expand_page_numbers,
    filename_from_image_url,
    parse_digitalarkivet_html,
)


class TestDownloadParser(unittest.TestCase):
    def test_extracts_og_image_and_klausul(self) -> None:
        html = (
            '<html><head>'
            '<meta property="og:image" content="https://media.digitalarkivet.no/view/image/urn:no-a1450-ft10101601281194.jpg"/>'
            '</head><body></body></html>'
        )
        meta = parse_digitalarkivet_html(html, view_url="https://media.digitalarkivet.no/view/73663/2")
        self.assertEqual(
            meta.og_image_url,
            "https://media.digitalarkivet.no/view/image/urn:no-a1450-ft10101601281194.jpg",
        )
        self.assertFalse(meta.klausulert)
        self.assertEqual(filename_from_image_url(meta.og_image_url or ""), "no-a1450-ft10101601281194.jpg")

    def test_detects_klausulert_button(self) -> None:
        html = (
            '<html><head><meta property="og:image" content="https://example/img:test123"/></head>'
            '<body><button class="btn-link danger">Sperret</button></body></html>'
        )
        meta = parse_digitalarkivet_html(html, view_url="https://example/1")
        self.assertTrue(meta.klausulert)
        self.assertEqual(filename_from_image_url(meta.og_image_url or ""), "test123.jpg")

    def test_expand_page_numbers(self) -> None:
        self.assertEqual(expand_page_numbers(2, 3), [2])
        self.assertEqual(expand_page_numbers(2, 5), [2, 3, 4])
        self.assertEqual(expand_page_numbers(7, 7), [7])


if __name__ == "__main__":
    unittest.main()
