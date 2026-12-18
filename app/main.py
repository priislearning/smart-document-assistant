
import json
import argparse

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

    # STEP 2: Extract text and metadata from the PDF
    result = process_pdf(args.file_path)

    if result.get("status") != "success":
        print(json.dumps(result, indent=4))
        return

    # STEP 3: Divide extracted text into chunks
    chunks = chunk_document(
        extracted_pages=result["extracted_pages"],
        filename=result["filename"],
        chunk_size=1000,
        overlap=150
    )

    if not chunks:
        print("No usable text chunks found in the document.")
        return

    # STEP 4: Generate embeddings for all document chunks
    embeddings = generate_embeddings(chunks)

    # STEP 5: Build the FAISS search index
    index = build_faiss_index(embeddings)

    # STEP 6: Display processing information
    print("\nDocument processing completed.")
    print(f"Pages: {result['page_count']}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {embeddings.shape[0]}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"FAISS vectors stored: {index.ntotal}")

    # STEP 7: Take a question from the user
    query = input("\nAsk a question about your PDF: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    # STEP 8: Generate an embedding for the question
    query_embedding = generate_query_embedding(query)

    # STEP 9: Search for the most relevant chunks
    retrieved_chunks = search_chunks(
        index=index,
        query_embedding=query_embedding,
        chunks=chunks,
        top_k=3
    )

    # STEP 10: Display the retrieved passages
    print("\nMost relevant passages:\n")

    for result in retrieved_chunks:

        print(f"Chunk ID: {result['chunk_id']}")

        print(
            f"Page: {result['metadata']['page_number']}"
        )

        print(
            f"Similarity: {result['similarity_score']:.4f}"
        )

        print(f"Text: {result['text']}")

        print("-" * 60)


if __name__ == "__main__":
    main()
