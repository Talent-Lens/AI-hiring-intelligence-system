import os
import re
import logging
import pdfplumber
import docx

logger = logging.getLogger("hirevision.utils")

def extract_text_from_file(path: str, return_layout: bool = False):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".txt", ".md", ".json"]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            txt = clean_text(f.read())
            return (txt, "single_column") if return_layout else txt
    elif ext in [".docx", ".doc"]:
        try:
            doc = docx.Document(path)
            full_text = [p.text for p in doc.paragraphs if p.text]
            for table in doc.tables:
                for row in table.rows:
                    row_txt = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_txt:
                        full_text.append(row_txt)
            try:
                for txbx in doc.element.xpath(".//w:txbxContent"):
                    tb_txt = " ".join(t.strip() for t in txbx.itertext() if t.strip()).strip()
                    if tb_txt and tb_txt not in full_text:
                        full_text.append(tb_txt)
            except Exception:
                pass
            txt = clean_text("\n".join(full_text))
            return (txt, "single_column") if return_layout else txt
        except Exception as e:
            print(f"docx parsing fallback for {path}: {e}")
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = clean_text(f.read())
                    return (txt, "single_column") if return_layout else txt
            except Exception:
                return ("", "single_column") if return_layout else ""
    else:
        return extract_text_from_pdf(path, return_layout=return_layout)


def extract_text_from_pdf(path: str, return_layout: bool = False):
    """
    Layout-aware PDF text extractor.
    Uses PyMuPDF (fitz) to detect multi-column vs single-column layouts.
    If multi-column: reads left column top-to-bottom, then right column top-to-bottom.
    If single-column: uses pdfplumber to guarantee exact regression compatibility.
    Falls back gracefully if either library encounters issues.
    Exposes layout='single_column' or layout='multi_column'.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in [".docx", ".doc", ".txt", ".md", ".json"]:
        return extract_text_from_file(path, return_layout=return_layout)

    layout = "single_column"
    text = ""
    is_multi = False

    try:
        import fitz
        doc = fitz.open(path)
        for page in doc:
            W = page.rect.width
            raw_blocks = page.get_text("blocks")
            blocks = [b for b in raw_blocks if b[6] == 0 and b[4].strip()]
            if len(blocks) < 6:
                continue
            for split_x in range(int(0.25 * W), int(0.65 * W), 5):
                left = [b for b in blocks if b[2] <= split_x + 5]
                right = [b for b in blocks if b[0] >= split_x - 5]
                spanning = [b for b in blocks if b[0] < split_x - 5 and b[2] > split_x + 5]
                if len(left) >= 2 and len(right) >= 2:
                    if len(spanning) / len(blocks) < 0.15:
                        is_multi = True
                        break
            if is_multi:
                break
    except Exception as e:
        logger.warning(f"PyMuPDF layout detection failed for {path}: {e}")
        is_multi = False

    if is_multi:
        layout = "multi_column"
        logger.info(f"PDF extraction for {path}: detected layout=multi_column. Using column-ordered PyMuPDF extraction.")
        try:
            import fitz
            doc = fitz.open(path)
            page_texts = []
            for page in doc:
                W = page.rect.width
                raw_blocks = page.get_text("blocks")
                blocks = [b for b in raw_blocks if b[6] == 0 and b[4].strip()]
                best_split = int(0.35 * W)
                for split_x in range(int(0.25 * W), int(0.65 * W), 5):
                    left = [b for b in blocks if b[2] <= split_x + 5]
                    right = [b for b in blocks if b[0] >= split_x - 5]
                    spanning = [b for b in blocks if b[0] < split_x - 5 and b[2] > split_x + 5]
                    if len(left) >= 3 and len(right) >= 3 and len(spanning) / len(blocks) < 0.15:
                        best_split = split_x
                        break

                left_b = sorted([b for b in blocks if b[2] <= best_split + 5], key=lambda b: (b[1], b[0]))
                right_b = sorted([b for b in blocks if b[0] >= best_split - 5], key=lambda b: (b[1], b[0]))
                top_span = sorted([b for b in blocks if b[0] < best_split - 5 and b[2] > best_split + 5 and b[3] <= 0.20 * page.rect.height], key=lambda b: (b[1], b[0]))
                bottom_span = sorted([b for b in blocks if b[0] < best_split - 5 and b[2] > best_split + 5 and b not in top_span], key=lambda b: (b[1], b[0]))

                parts = []
                if top_span:
                    parts.append("\n".join(b[4].strip() for b in top_span))
                if left_b:
                    parts.append("\n".join(b[4].strip() for b in left_b))
                if right_b:
                    parts.append("\n".join(b[4].strip() for b in right_b))
                if bottom_span:
                    parts.append("\n".join(b[4].strip() for b in bottom_span))
                page_texts.append("\n\n".join(parts))
            text = clean_text("\n\n".join(page_texts))
        except Exception as e:
            logger.warning(f"PyMuPDF extraction failed for {path}: {e}, falling back to pdfplumber")
            layout = "single_column"
            is_multi = False

    if not is_multi:
        layout = "single_column"
        logger.info(f"PDF extraction for {path}: detected layout=single_column. Using standard pdfplumber extraction.")
        try:
            with pdfplumber.open(path) as pdf:
                page_texts = [p.extract_text() for p in pdf.pages if p.extract_text()]
                text = clean_text("\n".join(page_texts))
        except Exception as e:
            logger.warning(f"pdfplumber extraction failed for {path}: {e}, trying raw file read")
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = clean_text(f.read())
            except Exception:
                text = ""

    if return_layout:
        return text, layout
    return text


def extract_hyperlinks_from_file(path: str) -> list:
    """Extracts target URLs and hyperlinks embedded in docx and pdf files."""
    ext = os.path.splitext(path)[1].lower()
    links = []
    if ext in [".docx", ".doc"]:
        try:
            doc = docx.Document(path)
            for rel in doc.part.rels.values():
                if "hyperlink" in rel.reltype:
                    target = str(rel.target_ref).strip()
                    if target and target not in links:
                        links.append(target)
        except Exception:
            pass
    elif ext == ".pdf":
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    for hl in (page.hyperlinks or []):
                        uri = hl.get("uri")
                        if uri and str(uri).strip() and str(uri).strip() not in links:
                            links.append(str(uri).strip())
        except Exception:
            pass
    return links


def clean_text(text: str) -> str:
    text = text.replace("\uf0b7", " ")
    text = text.replace("●", " ")
    text = re.sub(r'[^\S\n]+', ' ', text)  # collapse spaces but KEEP newlines
    text = re.sub(r'\n{3,}', '\n\n', text)  # max 2 consecutive newlines
    return text.strip()