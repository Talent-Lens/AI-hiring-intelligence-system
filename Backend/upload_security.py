import io
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Optional, Set, Tuple

ALLOWED_RESUME_EXTENSIONS: Set[str] = {".pdf", ".docx", ".txt"}
ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".webm", ".mp4", ".wav", ".ogg"}

EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
}


class UploadValidationError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def get_max_resume_bytes() -> int:
    return max(1024, int(os.getenv("MAX_RESUME_UPLOAD_BYTES", str(10 * 1024 * 1024))))


def get_max_video_bytes() -> int:
    return max(1024, int(os.getenv("MAX_VIDEO_UPLOAD_BYTES", str(100 * 1024 * 1024))))


def sanitize_filename(filename: Optional[str], allowed_extensions: Optional[Set[str]] = None) -> str:
    raw = str(filename or "").strip()
    if not raw or "\x00" in raw:
        raise UploadValidationError(400, "Invalid or empty filename.")
    if ".." in raw or "/" in raw or "\\" in raw:
        raise UploadValidationError(400, f"Invalid filename '{raw}': path separators and traversal are forbidden.")

    safe = re.sub(r"[^A-Za-z0-9._ \-()]", "_", Path(raw).name).strip()
    if not safe or safe in (".", ".."):
        raise UploadValidationError(400, "Invalid filename.")

    ext = Path(safe).suffix.lower()
    if allowed_extensions is not None and ext not in allowed_extensions:
        raise UploadValidationError(
            415,
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {', '.join(sorted(allowed_extensions))}.",
        )
    return safe


def validate_magic_bytes(filename: str, data: bytes, kind: str = "resume") -> str:
    """Validates file magic bytes / structure against declared extension and returns canonical MIME type."""
    if not data:
        raise UploadValidationError(400, f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if kind == "resume":
        if ext not in ALLOWED_RESUME_EXTENSIONS:
            raise UploadValidationError(415, f"Unsupported resume file type '{ext}'.")
        if ext == ".pdf":
            if not data.lstrip()[:8].startswith(b"%PDF-"):
                raise UploadValidationError(415, f"File '{filename}' lacks valid PDF magic bytes.")
        elif ext == ".docx":
            if not (data.startswith(b"PK\x03\x04") or data.startswith(b"PK\x05\x06")):
                raise UploadValidationError(415, f"File '{filename}' lacks valid DOCX/ZIP signature.")
            try:
                with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                    names = zf.namelist()
                    if not any(n.startswith("word/") for n in names):
                        raise UploadValidationError(415, f"File '{filename}' is a ZIP archive, not a valid DOCX document.")
            except UploadValidationError:
                raise
            except Exception:
                raise UploadValidationError(415, f"File '{filename}' is a corrupted or invalid DOCX archive.")
        elif ext == ".txt":
            head = data[:16]
            if (
                head.lstrip().startswith(b"%PDF-")
                or head.startswith((b"PK\x03\x04", b"\x7fELF", b"MZ", b"\x1a\x45\xdf\xa3", b"RIFF"))
            ):
                raise UploadValidationError(415, f"File '{filename}' contains a binary signature inside a .txt upload.")
            try:
                decoded = data.decode("utf-8")
            except UnicodeDecodeError:
                decoded = data.decode("latin-1", errors="replace")
            if decoded:
                non_printable = sum(1 for ch in decoded if (ord(ch) < 32 and ch not in "\n\r\t"))
                if (non_printable / len(decoded)) > 0.05:
                    raise UploadValidationError(415, f"File '{filename}' exceeds non-printable character ratio.")
        return EXT_TO_MIME[ext]

    if kind == "video":
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise UploadValidationError(415, f"Unsupported media file type '{ext}'.")
        if ext == ".webm":
            if not data.startswith(b"\x1a\x45\xdf\xa3"):
                raise UploadValidationError(415, f"File '{filename}' lacks valid WebM/EBML magic bytes.")
        elif ext == ".mp4":
            if len(data) < 12 or data[4:8] != b"ftyp":
                raise UploadValidationError(415, f"File '{filename}' lacks valid MP4 ftyp box header.")
        elif ext == ".wav":
            if len(data) < 12 or not (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
                raise UploadValidationError(415, f"File '{filename}' lacks valid WAV RIFF/WAVE header.")
        elif ext == ".ogg":
            if not data.startswith(b"OggS"):
                raise UploadValidationError(415, f"File '{filename}' lacks valid OggS header.")
        return EXT_TO_MIME[ext]

    raise UploadValidationError(400, f"Unknown upload validation kind '{kind}'.")


async def stream_upload_with_limit(upload_file: Any, max_bytes: int, chunk_size: int = 65536) -> bytes:
    """Streams an UploadFile in bounded chunks, aborting immediately with 413 if it exceeds max_bytes."""
    buf = bytearray()
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadValidationError(
                413,
                f"File '{getattr(upload_file, 'filename', 'upload')}' exceeds maximum allowed size ({max_bytes} bytes).",
            )
    if not buf and hasattr(upload_file, "file") and hasattr(upload_file.file, "seek"):
        try:
            upload_file.file.seek(0)
            while True:
                chunk = upload_file.file.read(chunk_size)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise UploadValidationError(
                        413,
                        f"File '{getattr(upload_file, 'filename', 'upload')}' exceeds maximum allowed size ({max_bytes} bytes).",
                    )
        except UploadValidationError:
            raise
        except Exception:
            pass
    return bytes(buf)


def validate_and_inspect_upload(
    filename: Optional[str],
    data: bytes,
    kind: str = "resume",
    max_bytes: Optional[int] = None,
) -> Tuple[str, str]:
    allowed = ALLOWED_RESUME_EXTENSIONS if kind == "resume" else ALLOWED_VIDEO_EXTENSIONS
    limit = max_bytes if max_bytes is not None else (get_max_resume_bytes() if kind == "resume" else get_max_video_bytes())
    if len(data) > limit:
        raise UploadValidationError(413, f"File exceeds maximum allowed size ({limit} bytes).")
    safe_name = sanitize_filename(filename, allowed_extensions=allowed)
    mime = validate_magic_bytes(safe_name, data, kind=kind)
    return safe_name, mime
