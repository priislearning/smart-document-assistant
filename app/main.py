
import json
import argparse

from app.document_processor import process_pdf
from app.chunker import chunk_document


def main():

    parser = argparse.ArgumentParser(
        description="Smart Document Intelligence Assistant"
    )

    parser.add_argument(
        "file_path",
        help="Path of the PDF document to process"
    )

    args = parser.parse_args()

    # Stage 1: Extract PDF content
    result = process_pdf(args.file_path)

    # Stop if PDF processing failed
    if result.get("status") != "success":
        print(json.dumps(result, indent=4))
        return

    # Stage 2: Divide extracted text into chunks
    chunks = chunk_document(
        extracted_pages=result["extracted_pages"],
        filename=result["filename"],
        chunk_size=1000,
        overlap=150
    )

    # Add chunking results to the original result
    result["chunk_count"] = len(chunks)
    result["chunks"] = chunks

    # Display the complete pipeline output
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
