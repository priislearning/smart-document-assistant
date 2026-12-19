
import json
import argparse

from google.genai import errors

from app.answer_generator import generate_answer
from app.document_processor import process_pdf
from app.chunker import chunk_document

from app.embeddings import (
    generate_embeddings,
    generate_query_embedding
)

from app.vector_store import (
    build_faiss_index,
    search_chunks
)

from app.storage import (
    get_document_hash,
    get_cache_directory,
    save_index,
    load_index,
    save_chunks,
    load_chunks
)


def main():

    # STEP 1: Read the PDF path from the command line
    parser = argparse.ArgumentParser(
        description="Smart Document Intelligence Assistant"
    )

    parser.add_argument(
        "file_path",
        help="Path of the PDF document to process"
    )

    args = parser.parse_args()

    # STEP 2: Generate a unique identifier for the PDF
    try:
        document_hash = get_document_hash(args.file_path)

    except FileNotFoundError as exc:
        print(f"\nError: {exc}")
        return

    # STEP 3: Identify where this document's cache is stored
    cache_dir = get_cache_directory(document_hash)

    index_path = cache_dir / "index.faiss"
    chunks_path = cache_dir / "chunks.json"

    # STEP 4: Check whether both cache files exist
    cache_exists = (
        index_path.is_file()
        and chunks_path.is_file()
    )

    if cache_exists:

        print("\nCached document found.")
        print("Loading document from persistent storage...")

        try:
            # Load the FAISS index and corresponding chunks
            index = load_index(index_path)
            chunks = load_chunks(chunks_path)

            # Validate that FAISS positions match chunk positions
            if index.ntotal != len(chunks):
                raise ValueError(
                    "FAISS index size and chunk count do not match."
                )

            if not chunks:
                raise ValueError("Stored chunks are empty.")

            # Validate embedding dimension
            if index.d <= 0:
                raise ValueError("Invalid FAISS embedding dimension.")

            page_count = max(
                chunk["metadata"]["page_number"]
                for chunk in chunks
            )

            print("Cached document loaded successfully.")

        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:

            print(f"\nCache could not be loaded: {exc}")
            print("Rebuilding document cache...")

            cache_exists = False

    else:

        print("\nNo complete cache found.")
        print("Starting document processing...")

    # STEP 5: Process the PDF if no valid cache was loaded
    if not cache_exists:

        # Extract text and metadata from PDF
        result = process_pdf(args.file_path)

        if result.get("status") != "success":
            print(json.dumps(result, indent=4))
            return

        # Divide extracted text into chunks
        chunks = chunk_document(
            extracted_pages=result["extracted_pages"],
            filename=result["filename"],
            chunk_size=1000,
            overlap=150
        )

        if not chunks:
            print("No usable text chunks found in the document.")
            return

        # Generate document embeddings
        embeddings = generate_embeddings(chunks)

        # Build the FAISS index
        index = build_faiss_index(embeddings)

        page_count = result["page_count"]

        # Save index and chunks to persistent storage
        save_index(index, index_path)
        save_chunks(chunks, chunks_path)

        print("\nDocument processed and cached successfully.")

    # STEP 6: Display document processing information
    print("\nDocument processing completed.")
    print(f"Pages: {page_count}")
    print(f"Chunks: {len(chunks)}")
    print(f"FAISS vectors stored: {index.ntotal}")
    print(f"Embedding dimensions: {index.d}")

    # STEP 7: Take a question from the user
    query = input("\nAsk a question about your PDF: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    # STEP 8: Generate an embedding for the question
    query_embedding = generate_query_embedding(query)

    # STEP 9: Retrieve the most relevant chunks
    retrieved_chunks = search_chunks(
        index=index,
        query_embedding=query_embedding,
        chunks=chunks,
        top_k=3
    )

    # STEP 10: Display retrieved passages
    if not retrieved_chunks:
        print("\nNo relevant information found in the document.")
        return

    print("\nMost relevant passages:\n")

    for result in retrieved_chunks:

        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Page: {result['metadata']['page_number']}")
        print(f"Similarity: {result['similarity_score']:.4f}")
        print(f"Text: {result['text']}")
        print("-" * 60)

    # STEP 11: Generate an answer using retrieved context
    print("\nSending question to Gemini...")

    try:

        answer = generate_answer(
            question=query,
            retrieved_chunks=retrieved_chunks
        )

        print("\nGenerated Answer:\n")
        print(answer)

    except errors.APIError as exc:

        print("\nGemini API is currently unavailable.")
        print(f"Error details: {exc}")
        print("Please try again later.")


if __name__ == "__main__":
    main()
