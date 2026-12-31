from statistics import median

from lectra.domain.ingestion import DocumentKind, ParsedPage

MIN_SLIDE_ASPECT_RATIO = 1.2
MAX_SLIDE_MEDIAN_CHARACTERS = 1000


def detect_document_kind(pages: list[ParsedPage]) -> DocumentKind:
    """Classify pages as slides when they are typically wide and sparse."""

    usable = [
        (page.width / page.height, len(page.text))
        for page in pages
        if page.text and page.width and page.height
    ]

    if not usable:
        return DocumentKind.PROSE

    ratios, lengths = zip(*usable, strict=True)

    if (
        median(ratios) > MIN_SLIDE_ASPECT_RATIO
        and median(lengths) < MAX_SLIDE_MEDIAN_CHARACTERS
    ):
        return DocumentKind.SLIDES

    return DocumentKind.PROSE
