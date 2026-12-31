from typing import Any

import pymupdf


def make_pdf(
    pages: list[tuple[float, float, str]],
    **save_options: Any,
) -> bytes:
    """Build an in-memory PDF from (width, height, text) pages."""

    with pymupdf.open() as document:
        for width, height, text in pages:
            page = document.new_page(width=width, height=height)

            if text:
                remaining = page.insert_textbox(
                    pymupdf.Rect(36, 36, width - 36, height - 36),
                    text,
                    fontsize=8,
                )
                assert remaining >= 0, "Text does not fit on the page."

        return document.tobytes(**save_options)
