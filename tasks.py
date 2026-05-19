import json
import os

import numpy as np
from celery import Celery
from pypdf import PdfReader
from qdrant_store import QDRANT_COLLECTION
from qdrant_store import get_qdrant_client
from qdrant_store import recreate_collection
from qdrant_store import upsert_chunks


REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "mcp_file_assistant",
    broker=REDIS_URL,
    backend=REDIS_URL
)


def extract_pdf_text(path):

    content = ""

    reader = PdfReader(path)

    for page in reader.pages:

        text = page.extract_text()

        if text:

            content += text + "\n"

    if content.strip():

        return content

    try:

        import pytesseract
        from pdf2image import convert_from_path

        images = convert_from_path(path)

        for image in images:

            content += pytesseract.image_to_string(image) + "\n"

        return content

    except Exception as e:

        raise RuntimeError(
            "OCR failed. Install Tesseract OCR software and Poppler, "
            "then make sure both are available in PATH. "
            f"Original error: {e}"
        )


def collect_chunks(path, chunk_size):

    stored_data = []
    all_chunks = []
    all_sources = []

    for filename in os.listdir(path):

        full_path = os.path.join(path, filename)

        if filename.endswith(".txt"):

            with open(full_path, "r", encoding="utf-8") as file:

                content = file.read()

        elif filename.endswith(".pdf"):

            content = extract_pdf_text(full_path)

        else:

            continue

        words = content.split()

        if not words:

            continue

        for i in range(0, len(words), chunk_size):

            chunk = " ".join(words[i:i + chunk_size])

            all_chunks.append(chunk)
            all_sources.append(filename)

            stored_data.append({
                "chunk": chunk,
                "source": filename
            })

    return all_chunks, all_sources, stored_data


@celery_app.task(bind=True)
def index_directory_task(
    self,
    path,
    metadata_path="metadata.json",
    chunk_size=500
):

    self.update_state(
        state="PROGRESS",
        meta={"status": "Collecting document chunks"}
    )

    all_chunks, all_sources, stored_data = collect_chunks(
        path,
        chunk_size
    )

    if not all_chunks:

        return {
            "status": "No valid text found for indexing",
            "documents_indexed": 0,
            "chunks_indexed": 0
        }

    self.update_state(
        state="PROGRESS",
        meta={
            "status": "Creating embeddings",
            "chunks_indexed": len(all_chunks)
        }
    )

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    embeddings = model.encode(all_chunks)

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    self.update_state(
        state="PROGRESS",
        meta={"status": "Saving Qdrant collection and metadata"}
    )

    qdrant_client = get_qdrant_client()

    recreate_collection(
        qdrant_client,
        dimension
    )

    upsert_chunks(
        qdrant_client,
        all_chunks,
        all_sources,
        embeddings
    )

    qdrant_client.close()

    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(
            stored_data,
            file,
            ensure_ascii=False,
            indent=2
        )

    return {
        "status": "Directory indexed successfully",
        "documents_indexed": len(set(
            item["source"] for item in stored_data
        )),
        "chunks_indexed": len(all_chunks),
        "embedding_dimension": dimension,
        "collection": QDRANT_COLLECTION,
        "metadata_path": metadata_path
    }
