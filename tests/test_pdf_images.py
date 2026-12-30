import shutil

import pymupdf
import pytest
from PIL import Image, ImageDraw

from app.generation.generator import check_citations
from app.ingestion.parsers import extract_pdf_images
from app.ingestion.pipeline import ingest_path
from app.ranking.reranker import Candidate, fuse
from app.retrieval.faiss_index import FaissIndex
from app.retrieval.keyword import KeywordIndex
from app.retrieval.retriever import Retriever


@pytest.fixture
def report_pdf(tmp_path):
    """Page 1: text, a chart and the logo. Page 2: text and the logo again. Page 3: a scan."""
    def picture(name, size, text=None):
        im = Image.new("RGB", size, "white")
        if text:
            ImageDraw.Draw(im).text((40, 60), text, fill="black", font_size=48)
        im.save(tmp_path / name)
        return str(tmp_path / name)

    chart = picture("chart.png", (900, 300), "Pump pressure 47 bar")
    logo = picture("logo.png", (120, 120))
    tiny = picture("tiny.png", (20, 20))
    scan = picture("scan.png", (1000, 1400), "Invoice total 9120")
    doc = pymupdf.open()
    for number, pictures in enumerate([[chart, logo, tiny], [logo]], start=1):
        page = doc.new_page()
        page.insert_text((50, 50), f"This is page {number} of the maintenance report.")
        for i, p in enumerate(pictures):
            page.insert_image(pymupdf.Rect(50, 100 + 200 * i, 350, 250 + 200 * i), filename=p)
    page = doc.new_page()
    page.insert_image(page.rect, filename=scan)
    path = tmp_path / "report.pdf"
    doc.save(path)
    return path


def test_pictures_and_scanned_pages_are_extracted_once(report_pdf, tmp_path):
    found = extract_pdf_images(report_pdf, tmp_path / "out")
    assert [(i.page_number, i.is_scan) for i in found] == [(1, False), (1, False), (3, True)]
    assert all(i.path.is_file() for i in found)


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs the tesseract program")
def test_questions_are_answered_from_a_chart_and_from_a_scan(report_pdf, tmp_path, tmp_db, fake_embedder, monkeypatch):
    monkeypatch.setattr("app.ingestion.pipeline.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.ingestion.captioning.settings.enable_captioning", False)
    text_index, image_index = (FaissIndex(dim=fake_embedder.embedding_dim) for _ in range(2))
    ingest_path(report_pdf, tmp_db, text_index, image_index, fake_embedder)
    retriever = Retriever(tmp_db, text_index, image_index, fake_embedder)

    chart = retriever.search(query_text="pump pressure")[0]
    assert (chart.modality, chart.page_number) == ("image", 1)
    scan = retriever.search(query_text="invoice total")
    assert {r.modality for r in scan[:2]} == {"text", "image"}
    assert all(r.page_number == 3 for r in scan[:2])


def test_a_good_picture_is_not_buried_under_weaker_text():
    text = [Candidate(f"t{i}", "text", 0.8 - i / 100, text=f"text {i}") for i in range(5)]
    image = [Candidate("chart", "image", 0.27, text="a chart")]
    assert "chart" in [c.chunk_id for c in fuse({"clip_text": text, "clip_image": image}, top_k=2)]


def test_agreement_between_lists_wins_and_copies_are_dropped():
    def c(i, text):
        return Candidate(i, "text", 0.5, text=text)

    out = fuse({"a": [c("1", "x"), c("2", "y")], "b": [c("2", "y"), c("3", "x")]})
    assert [x.chunk_id for x in out] == ["2", "1"]


def test_keyword_search_prefers_rare_words_and_ignores_unrelated_text():
    index = KeywordIndex([("a", "the pump report"), ("b", "report report"), ("c", "nothing here")])
    assert [i for i, _ in index.search("what does the pump report say", 5)] == ["a", "b"]
    assert KeywordIndex([]).search("pump", 5) == []


def test_citations_are_checked_against_the_evidence():
    assert check_citations("Yes [E1]. Also [E2, E9] and E3.", 3) == ([1, 2], [9])
