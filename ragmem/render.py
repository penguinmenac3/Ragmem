"""Recreate the picture for a chunk from its source file. Nothing rendered is stored.

A new format only needs a branch in pages(), e.g. slides converted to PDF first.
"""
import threading

from PIL import Image, ImageOps

PDFIUM = threading.Lock()  # pdfium is not thread-safe


def load_image(path, long_side=2048):
    with Image.open(path) as im:
        picture = ImageOps.exif_transpose(im).convert("RGB")
    picture.thumbnail((long_side, long_side))
    return picture


def _render(pdf, number, long_side):
    page = pdf[number]
    return page.render(scale=long_side / max(page.get_size())).to_pil().convert("RGB")


def pages(path, long_side=1600, on_count=None):
    """Yield every PDF page as an image, one at a time."""
    import pypdfium2 as pdfium
    with PDFIUM:
        pdf = pdfium.PdfDocument(str(path))
        count = len(pdf)
    try:
        if on_count:
            on_count(count)
        for number in range(count):
            with PDFIUM:
                picture = _render(pdf, number, long_side)
            yield picture
    finally:
        with PDFIUM:
            pdf.close()


def pdf_page(path, number, long_side=1600):
    """(image, embedded text layer, page count) for a zero-based page number."""
    import pypdfium2 as pdfium
    with PDFIUM:
        pdf = pdfium.PdfDocument(str(path))
        try:
            if not 0 <= number < len(pdf):
                raise ValueError(f"Page must be between 1 and {len(pdf)}")
            text = pdf[number].get_textpage().get_text_bounded()
            return _render(pdf, number, long_side), text, len(pdf)
        finally:
            pdf.close()
