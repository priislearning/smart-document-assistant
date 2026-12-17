
from pathlib import Path
import pymupdf


def extract_pdf_content(document) -> list:
    """
    Extract text from every page of a PDF.

    Returns a list containing page number, extracted text,
    and character count for each page.
    """

    extracted_pages = []

    for page_number, page in enumerate(document, start=1):

        # Extract text from the current page
        text = page.get_text("text") or ""

        # Clean the extracted text
        cleaned_text = text.strip()

        # Store page information
        page_data = {
            "page_number": page_number,
            "text": cleaned_text,
            "character_count": len(cleaned_text)
        }

        extracted_pages.append(page_data)

    return extracted_pages


def process_pdf(file_path: str) -> dict:
    """
    Validate a PDF and extract its content and metadata.
    """

    path = Path(file_path)

    # 1. Validate the file path
    if not path.exists():
        return {
            "status": "error",
            "message": "File does not exist."
        }

    if not path.is_file():
        return {
            "status": "error",
            "message": "The provided path is not a file."
        }

    if path.suffix.lower() != ".pdf":
        return {
            "status": "error",
            "message": "Only PDF files are supported."
        }

    try:
        # 2. Open the PDF using PyMuPDF
        with pymupdf.open(str(path)) as document:

            # 3. Check for password protection
            if document.needs_pass:
                return {
                    "status": "error",
                    "message": "Encrypted PDFs are not supported yet."
                }

            # 4. Extract metadata
            metadata = document.metadata or {}

            # 5. Extract text from all pages
            extracted_pages = extract_pdf_content(document)

            # 6. Calculate total extracted characters
            total_characters = sum(
                page["character_count"]
                for page in extracted_pages
            )

            # 7. Identify pages without extracted text
            pages_without_text = [
                page["page_number"]
                for page in extracted_pages
                if not page["text"]
            ]

            # 8. Determine extraction status
            if total_characters == 0:
                extraction_status = "no_text_extracted"

            elif pages_without_text:
                extraction_status = "partial_text_extracted"

            else:
                extraction_status = "text_extracted"

            # 9. Return structured document information
            return {
                "filename": path.name,
                "file_type": "pdf",
                "status": "success",
                "page_count": len(document),
                "file_size_bytes": path.stat().st_size,

                "metadata": {
                    "title": metadata.get("title"),
                    "author": metadata.get("author"),
                    "creator": metadata.get("creator")
                },

                "extraction_status": extraction_status,
                "total_characters": total_characters,
                "pages_without_text": pages_without_text,
                "extracted_pages": extracted_pages
            }

    except PermissionError:
        return {
            "status": "error",
            "message": "Permission denied while reading the file."
        }

    except Exception as error:
        return {
            "status": "error",
            "message": f"Unexpected error: {str(error)}"
        }
