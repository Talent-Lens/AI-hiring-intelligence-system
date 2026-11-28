import os
import re
import logging
import zipfile
import pdfplumber
import docx

logger = logging.getLogger("hirevision.utils")

class UnsupportedFileType(ValueError):
    """Raised when an uploaded file is not an allowed resume format or has mismatched magic bytes."""
    pass

class UnparseableTextError(ValueError):
    """Raised when extracted text has too high a share of non-printable characters."""
    pass

def validate_file_magic_bytes(path: str) -> str:
    """
    Validates file extension and magic bytes.
    Accepts only .pdf, .docx, and .txt.
    Raises UnsupportedFileType if invalid or mismatched.
    """
    ext = os.path.splitext(path)[1].lower()
    allowed = [".pdf", ".docx", ".txt"]
    if ext not in allowed:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext}' for file '{path}'. Allowed extensions: {', '.join(allowed)}"
        )

    try:
        with open(path, "rb") as f:
            header = f.read(2048)
    except Exception as e:
        raise UnsupportedFileType(f"Unable to read file '{path}': {e}")

    if ext == ".pdf":
        if b"%PDF-" not in header[:1024]:
            raise UnsupportedFileType(f"File '{path}' has .pdf extension but lacks PDF magic bytes (%PDF-).")
    elif ext == ".docx":
        if not header.startswith(b"PK\x03\x04") and not zipfile.is_zipfile(path):
            raise UnsupportedFileType(f"File '{path}' has .docx extension but lacks ZIP magic bytes (PK\\x03\\x04).")
    elif ext == ".txt":
        if b"%PDF-" in header[:1024]:
            raise UnsupportedFileType(f"File '{path}' has .txt extension but contains PDF binary signature.")
        if header.startswith(b"PK\x03\x04") or zipfile.is_zipfile(path):
            raise UnsupportedFileType(f"File '{path}' has .txt extension but contains ZIP/DOCX binary signature.")
        if b"\x00" in header:
            raise UnsupportedFileType(f"File '{path}' has .txt extension but contains binary null bytes.")

    return ext

def validate_printable_text(text: str, max_non_printable_ratio: float = 0.05) -> None:
    """Rejects extracted text with a high share of non-printable characters."""
    if not text:
        return
    non_printable = sum(1 for c in text if not (c.isprintable() or c in "\n\r\t"))
    ratio = non_printable / float(len(text))
    if ratio > max_non_printable_ratio:
        raise UnsupportedFileType(
            f"Extracted text rejected: non-printable character ratio {ratio:.2%} exceeds threshold {max_non_printable_ratio:.2%}."
        )

def extract_text_from_file(path: str, return_layout: bool = False):
    ext = validate_file_magic_bytes(path)
    
    # Check configured non-printable ratio
    max_non_printable_ratio = 0.05
    try:
        from NLP_Engine.decision.scorer import load_scoring_config
        cfg = load_scoring_config()
        max_non_printable_ratio = float(cfg.get("uploads", {}).get("max_non_printable_ratio", 0.05))
    except Exception:
        pass

    if ext == ".txt":
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = clean_text(f.read())
                validate_printable_text(txt, max_non_printable_ratio=max_non_printable_ratio)
                return (txt, "single_column") if return_layout else txt
        except UnsupportedFileType:
            raise
        except Exception as e:
            raise UnsupportedFileType(f"Failed to read text file {path}: {e}")
    elif ext == ".docx":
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
            validate_printable_text(txt, max_non_printable_ratio=max_non_printable_ratio)
            return (txt, "single_column") if return_layout else txt
        except UnsupportedFileType:
            raise
        except Exception as e:
            raise UnsupportedFileType(f"Failed to parse docx file {path}: {e}")
    elif ext == ".pdf":
        txt, layout = extract_text_from_pdf(path, return_layout=True)
        validate_printable_text(txt, max_non_printable_ratio=max_non_printable_ratio)
        return (txt, layout) if return_layout else txt
    else:
        raise UnsupportedFileType(f"Unsupported file type '{ext}' for file '{path}'.")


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
        try:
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
        finally:
            doc.close()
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
            try:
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
            finally:
                doc.close()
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
                # Extract each page once (calling extract_text() in both filter and value doubles PDF parse cost)
                page_texts = [t for p in pdf.pages for t in (p.extract_text(),) if t]
                text = clean_text("\n".join(page_texts))
        except Exception as e:
            logger.warning(f"pdfplumber extraction failed for {path}: {e}")
            raise UnsupportedFileType(f"PDF extraction failed for {path}: {e}")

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