from pathlib import Path

import pytest
from fake_embeddings import FailingEmbeddings, WordEmbeddings
from langchain_core.embeddings import Embeddings
from pdf_factory import make_pdf

from lectra.cli import preview, run


class Lectra:
    """Runs each command separately, as the terminal would."""

    def __init__(self, folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.folder = folder
        self._capsys = capsys

    def __call__(
        self, *argv: str, embeddings: Embeddings | None = None
    ) -> tuple[int, str, str]:
        code = run(
            list(argv),
            location=str(self.folder / "data" / "library"),
            embeddings=embeddings or WordEmbeddings(),
        )
        output = self._capsys.readouterr()
        return code, output.out, output.err

    def text(self, name: str, content: str) -> str:
        path = self.folder / name
        path.write_text(content)
        return str(path)

    def slides(self, name: str, *pages: str) -> str:
        path = self.folder / name
        path.write_bytes(make_pdf([(720, 405, page) for page in pages]))
        return str(path)


@pytest.fixture
def lectra(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Lectra:
    return Lectra(tmp_path, capsys)


def test_add_then_search(lectra: Lectra) -> None:
    slides = lectra.slides("week1.pdf", "Paging divides memory into frames.")
    notes = lectra.text("notes.txt", "Threads share resources.")

    code, output, _ = lectra("add", slides, notes)
    assert code == 0
    assert "Added week1.pdf (slides, 1 chunk)." in output
    assert "Added notes.txt (prose, 1 chunk)." in output

    code, output, _ = lectra("search", "paging memory", "--top-k", "1")
    assert code == 0
    assert "1. week1.pdf, page 1\n" in output
    assert "Paging divides memory into frames." in output


def test_text_results_have_no_page(lectra: Lectra) -> None:
    lectra("add", lectra.text("notes.txt", "Threads share resources."))

    assert "1. notes.txt\n" in lectra("search", "threads")[1]


def test_merged_slides_show_a_page_range(lectra: Lectra) -> None:
    lectra("add", lectra.slides("week1.pdf", "Paging.", "Frames."))

    assert "1. week1.pdf, pages 1-2\n" in lectra("search", "paging")[1]


def test_add_reports_pages_without_text(lectra: Lectra) -> None:
    path = lectra.slides("week1.pdf", "Paging", "", "Threads", "")

    assert "No text on pages 2, 4." in lectra("add", path)[1]


def test_add_continues_after_a_bad_file(lectra: Lectra) -> None:
    missing = str(lectra.folder / "missing.pdf")
    good = lectra.text("notes.txt", "Threads share resources.")

    code, _, errors = lectra("add", missing, good)

    assert code == 1
    assert "missing.pdf" in errors
    assert "notes.txt" in lectra("list")[1]


def test_kind_override(lectra: Lectra) -> None:
    lectra("add", lectra.slides("week1.pdf", "Paging"), "--kind", "prose")

    assert "prose" in lectra("list")[1]


def test_list(lectra: Lectra) -> None:
    path = lectra.text("notes.txt", "Threads share resources.")
    lectra("add", path)

    code, output, _ = lectra("list")

    assert code == 0
    assert "notes.txt (prose, 1 chunk)" in output
    assert path in output


def test_list_when_empty(lectra: Lectra) -> None:
    code, output, _ = lectra("list")

    assert code == 0
    assert "lectra add" in output


def test_remove_keeps_the_file_on_disk(lectra: Lectra) -> None:
    path = lectra.text("notes.txt", "Threads share resources.")
    lectra("add", path)

    assert lectra("remove", "notes.txt")[0] == 0
    assert "notes.txt" not in lectra("list")[1]
    assert Path(path).read_text() == "Threads share resources."


def test_search_strategy(lectra: Lectra) -> None:
    lectra("add", lectra.text("notes.txt", "Threads share resources."))

    code, output, _ = lectra("search", "photosynthesis", "--strategy", "bm25")

    assert (code, output) == (0, "No matches.\n")


def test_errors_are_one_line(lectra: Lectra) -> None:
    path = lectra.text("notes.txt", "Threads share resources.")

    for code, output, errors in [
        lectra("search", "threads"),
        lectra("search", "  "),
        lectra("remove", "missing.txt"),
        lectra("add", path, embeddings=FailingEmbeddings()),
    ]:
        assert code == 1
        assert output == ""
        assert errors.count("\n") == 1
        assert "Traceback" not in errors


def test_copies_are_both_searchable(lectra: Lectra) -> None:
    first = lectra.text("week1.txt", "Paging uses frames.")
    second = lectra.text("week2.txt", "Paging uses frames.")
    lectra("add", first, second)

    output = lectra("search", "paging")[1]

    assert "week1.txt" in output
    assert "week2.txt" in output


def test_stopping_is_quiet(lectra: Lectra) -> None:
    class StoppedEmbeddings(WordEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise KeyboardInterrupt

    path = lectra.text("notes.txt", "Threads share resources.")

    assert lectra("add", path, embeddings=StoppedEmbeddings()) == (
        130,
        "",
        "Stopped.\n",
    )


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_top_k_must_be_positive(lectra: Lectra, value: str) -> None:
    with pytest.raises(SystemExit):
        lectra("search", "threads", "--top-k", value)


def test_short_preview_is_unchanged() -> None:
    assert preview("Threads share resources.", "threads") == "Threads share resources."


def test_preview_is_short_and_on_one_line() -> None:
    shown = preview("Threads share\n\nresources. " * 40, "threads")

    assert 0 < len(shown) <= 300
    assert "\n" not in shown


FILLER = "Filler sentence number one. " * 20


def test_preview_shows_the_matching_part() -> None:
    text = f"{FILLER}Paging divides memory into frames. {FILLER}"

    shown = preview(text, "How does PAGING work?")

    assert "Paging divides memory into frames." in shown
    assert shown.startswith("...")
    assert shown.endswith("...")
    assert len(shown) <= 300


def test_preview_prefers_the_part_with_most_query_words() -> None:
    text = f"What is this? {FILLER}Full RAM evicts pages. {FILLER}"

    assert "Full RAM evicts pages." in preview(text, "What happens when RAM is full?")


def test_preview_without_matches_shows_the_beginning() -> None:
    shown = preview(f"Opening words. {FILLER}", "photosynthesis")

    assert shown.startswith("Opening words.")
    assert len(shown) <= 300


def test_preview_can_reach_the_end() -> None:
    shown = preview(f"{FILLER}The last word is semaphore", "semaphore")

    assert shown.endswith("The last word is semaphore")


def test_preview_of_one_long_word_is_short() -> None:
    assert 0 < len(preview("x" * 900, "x")) <= 300
