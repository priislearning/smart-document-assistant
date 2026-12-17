
def chunk_document(
    extracted_pages: list,
    filename: str,
    chunk_size: int = 1000,
    overlap: int = 150
) -> list:
    """
    Divide extracted document text into overlapping chunks.

    Each chunk retains its source filename and page number.
    """

    # Validate chunking parameters
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []
    chunk_id = 0

    # Process each extracted page
    for page in extracted_pages:

        text = page["text"]
        page_number = page["page_number"]

        # Skip pages with no extracted text
        if not text:
            continue

        # Calculate how far to move before creating the next chunk
        step_size = chunk_size - overlap

        # Generate chunks using a sliding window
        for start in range(0, len(text), step_size):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            # Ignore empty chunks
            if not chunk_text:
                continue

            chunk = {
                "chunk_id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "filename": filename,
                    "page_number": page_number,
                    "start_char": start,
                    "end_char": end
                }
            }

            chunks.append(chunk)
            chunk_id += 1

            # Stop once we reach the end of this page
            if end == len(text):
                break

    return chunks
