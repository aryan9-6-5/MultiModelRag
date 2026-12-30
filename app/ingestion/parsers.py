"""Format-specific text/page extraction. Add a new format by adding a parse_* function
and registering it in EXTENSION_PARSERS."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf

MIN_IMAGE_SIDE = 100  # px; smaller ones are icons, bullets and rules
SCAN_DPI = 200

TEXT_EXTENSIONS = {".txt", ".md"}
PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Returns [(page_number, text), ...], 1-indexed pages. Skips blank pages."""
    doc = pymupdf.open(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            pages.append((i, text))
    doc.close()
    return pages


@dataclass(frozen=True)
class PdfImage:
    page_number: int
    path: Path
    is_scan: bool  # a whole page with no text layer, rendered to a picture


def extract_pdf_images(path: str | Path, out_dir: str | Path) -> list[PdfImage]:
    """Save what `parse_pdf` cannot read: pictures inside the PDF, and whole pages
    that have no text layer (scans, drawings). A picture repeated across pages, such
    as a logo, is kept once."""
    stem, out = Path(path).stem, Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    found: list[PdfImage] = []
    seen: set[str] = set()
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            pictures = page.get_images(full=True)
            if not page.get_text().strip():
                if pictures or page.get_drawings():
                    target = out / f"{stem}-p{number}.png"
                    page.get_pixmap(dpi=SCAN_DPI).save(target)
                    found.append(PdfImage(number, target, is_scan=True))
                continue
            for picture in pictures:
                pixmap = pymupdf.Pixmap(doc, picture[0])
                if min(pixmap.width, pixmap.height) < MIN_IMAGE_SIDE:
                    continue
                if pixmap.colorspace is None:  # a mask, not a picture
                    continue
                if pixmap.colorspace.n > 3:  # CMYK
                    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                digest = hashlib.sha256(pixmap.samples).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                target = out / f"{stem}-p{number}-{digest[:8]}.png"
                pixmap.save(target)
                found.append(PdfImage(number, target, is_scan=False))
    return found


def parse_text_file(path: str | Path) -> list[tuple[int, str]]:
    text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    return [(1, text)] if text else []


def detect_file_type(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in TEXT_EXTENSIONS:
        return "txt" if ext == ".txt" else "md"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    raise ValueError(f"Unsupported file extension: {ext}")


def extract_pages(path: str | Path) -> list[tuple[int, str]]:
    """Dispatch to the right parser based on extension. Returns [(page_number, text)]."""
    file_type = detect_file_type(path)
    if file_type == "pdf":
        return parse_pdf(path)
    if file_type in ("txt", "md"):
        return parse_text_file(path)
    raise ValueError(f"extract_pages does not handle file_type={file_type}")
