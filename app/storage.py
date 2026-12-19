
import hashlib
import json
from pathlib import Path

import faiss


# Project root: smart-document-assistant/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All cached documents will be stored here.
STORAGE_DIR = PROJECT_ROOT / "storage"


def get_document_hash(file_path: str) -> str:
    """
    Generate a SHA-256 hash from the PDF's contents.

    If the PDF changes, its hash changes too.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def get_cache_directory(document_hash: str) -> Path:
    """
    Return the cache directory for a particular PDF.
    """

    return STORAGE_DIR / document_hash


def save_index(index, file_path: Path) -> None:
    """Save a FAISS index to disk."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(file_path))


def load_index(file_path: Path):
    """Load a previously saved FAISS index."""

    if not file_path.is_file():
        raise FileNotFoundError(f"FAISS index not found: {file_path}")

    return faiss.read_index(str(file_path))


def save_chunks(chunks: list[dict], file_path: Path) -> None:
    """Save chunk text and metadata as JSON."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


def load_chunks(file_path: Path) -> list[dict]:
    """Load chunk text and metadata from JSON."""

    if not file_path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Stored chunks must be a list.")

    return chunks
