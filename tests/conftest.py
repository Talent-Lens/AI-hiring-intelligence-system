import sys
import pytest
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "private: marks tests that require private unredacted candidate resumes in uploads/"
    )

def pytest_collection_modifyitems(config, items):
    uploads_dir = root_dir / "uploads"
    has_private_resumes = (
        uploads_dir.exists() and
        len(list(uploads_dir.glob("*.pdf"))) + len(list(uploads_dir.glob("*.docx"))) > 0
    )

    skip_private = pytest.mark.skip(
        reason="Private candidate resume fixtures in uploads/ not present on fresh clone"
    )

    for item in items:
        if "private" in item.keywords and not has_private_resumes:
            item.add_marker(skip_private)
