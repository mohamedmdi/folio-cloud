from contextlib import closing
from functools import lru_cache
from threading import Lock
import pypdfium2 as pdf

lock = Lock()


class PDFReadError(Exception):
    """A document or OCR failure with a message safe to show to the user."""


@lru_cache(maxsize=1)
def reader():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

def extract(content, on_page=None):
    if not content:
        raise PDFReadError("The upload is empty. Choose a PDF with content.")
    pages = []
    with lock:
        try:
            with closing(pdf.PdfDocument(content)) as doc:
                if len(doc) > 10:
                    raise PDFReadError("Choose a resume of up to 10 pages for this demo.")
                for index, page in enumerate(doc, 1):
                    with closing(page):
                        pages.append(_page_text(page, index, len(doc), on_page))
        except pdf.PdfiumError as exc:
            if "password" in str(exc).lower():
                raise PDFReadError("This PDF needs a password. Upload an unlocked copy.") from exc
            raise PDFReadError("The PDF could not be decoded. Try exporting a fresh PDF from the original document.") from exc
    return '\n'.join(pages)


def _page_text(page, index, total, on_page):
    with closing(page.get_textpage()) as textpage:
        text = textpage.get_text_bounded()
    needs_ocr = len(text.strip()) < 20
    if on_page:
        on_page(index, total, needs_ocr)
    if not needs_ocr:
        return text
    try:
        scale = min(2, 2200/max(page.get_size()))
        with closing(page.render(scale=scale)) as bitmap:
            image = bitmap.to_numpy().copy()
        lines, _ = reader()(image)
    except Exception as exc:
        raise PDFReadError(f"Text recognition failed on page {index}. Try a text-based PDF or check the RapidOCR installation.") from exc
    return ' '.join(line[1] for line in lines) if lines else text
