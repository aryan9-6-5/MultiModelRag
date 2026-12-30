"""Make the sample document for the web page: frontend/sample/.

    python tools/make_sample.py      # needs matplotlib and the tesseract program

An invented library's yearly report. One answer is only in the text, one only in a
chart, and one only on a scanned page, so it shows what the system adds over plain
text search. It goes through the project's own PDF reader and OCR.
"""
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.ingestion.captioning import run_ocr  # noqa: E402
from app.ingestion.parsers import extract_pdf_images, parse_pdf  # noqa: E402

OUT = ROOT / "frontend" / "sample"
VISITORS = {"Jan": 410, "Feb": 455, "Mar": 520, "Apr": 690, "May": 940, "Jun": 610}
TEXT = """Lakeside Reading Room: half-year report (an invented example)

The reading room opens from 8 am to 8 pm on weekdays and from 10 am to 2 pm on Sundays.
It is closed on public holidays. Members may borrow four books at a time for three weeks.

This half-year we added 312 books, most of them chosen by members through the request
box near the entrance. Children's science books were asked for most often.

Volunteers ran a story hour every Saturday morning. Visitor numbers are in the chart."""


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
        bars = ax.bar(VISITORS.keys(), VISITORS.values(), color=["#2f5d8a"] * 4 + ["#d9482b"] + ["#2f5d8a"])
        ax.bar_label(bars, fontsize=15)
        ax.set_title("Visitors by month: May was the busiest", fontsize=18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=14)
        fig.tight_layout()
        fig.savefig(tmp / "chart.png")

        scan = Image.new("RGB", (1240, 1750), "#f3efe4")
        draw = ImageDraw.Draw(scan)
        font = lambda size: ImageFont.truetype("DejaVuSansMono.ttf", size)  # noqa: E731
        for y, size, line in [
            (170, 54, "REPAIR INVOICE"), (300, 36, "Lakeside Reading Room"), (420, 36, "Roof repair, east side"),
            (490, 36, "Labour            Rs 18,500"), (560, 36, "Tiles and sealant Rs 29,700"),
            (690, 44, "TOTAL     Rs 48,200"), (820, 36, "Paid on 12 March"),
        ]:
            draw.text((150, y), line, fill="#2b2b33", font=font(size))
        draw.line((150, 650, 1000, 650), fill="#2b2b33", width=4)
        rng = random.Random(1)
        for _ in range(2500):
            draw.point((rng.randrange(1240), rng.randrange(1750)), fill="#8d877a")
        scan.rotate(0.6, fillcolor="#f3efe4").filter(ImageFilter.GaussianBlur(0.7)).save(tmp / "scan.png")

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 535, 380), TEXT, fontsize=12, lineheight=1.4)
        page.insert_image(pymupdf.Rect(60, 400, 535, 650), filename=str(tmp / "chart.png"))
        page = doc.new_page()
        page.insert_image(page.rect, filename=str(tmp / "scan.png"))
        shutil.rmtree(OUT, ignore_errors=True)
        OUT.mkdir(parents=True)
        pdf = OUT / "library-report.pdf"
        doc.save(pdf, garbage=4, deflate=True)

        chunks = [{"modality": "text", "page": n, "text": t} for n, t in parse_pdf(pdf)]
        for image in extract_pdf_images(pdf, tmp / "images"):
            name = f"page-{image.page_number}-{'scan' if image.is_scan else 'chart'}.webp"
            picture = Image.open(image.path).convert("RGB")
            picture.thumbnail((1000, 1000))
            picture.save(OUT / name, quality=82)
            text = run_ocr(image.path)
            chunks.append({"modality": "image", "page": image.page_number, "text": text, "image": f"sample/{name}"})
            if image.is_scan and text:
                chunks.append({"modality": "text", "page": image.page_number, "text": text})
        (OUT / "sample.json").write_text(json.dumps({"name": pdf.name, "chunks": chunks}, indent=2) + "\n")


if __name__ == "__main__":
    main()
