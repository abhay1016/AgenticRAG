import os
import json
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_store import get_qdrant_client
from qdrant_store import recreate_collection
from qdrant_store import upsert_chunks


def extract_pdf_text(path):

    content = ""

    reader = PdfReader(path)

    for page in reader.pages:

        text = page.extract_text()

        if text:

            content += text + "\n"

    if content.strip():

        return content

    print("No embedded text found. Running OCR...")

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


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# PATHS
# =====================================================

DATA_FOLDER = "data"

METADATA_PATH = "metadata.json"

# =====================================================
# STORAGE
# =====================================================

stored_data = []

all_chunks = []

all_sources = []

# =====================================================
# READ FILES
# =====================================================

for filename in os.listdir(DATA_FOLDER):

    path = os.path.join(
        DATA_FOLDER,
        filename
    )

    content = ""

    # =================================================
    # TXT FILES
    # =================================================

    if filename.endswith(".txt"):

        print(f"Reading TXT: {filename}")

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            content = file.read()

    # =================================================
    # PDF FILES
    # =================================================

    elif filename.endswith(".pdf"):

        print(f"Reading PDF: {filename}")

        try:

            content = extract_pdf_text(path)

            if content.strip():

                print(f"Text extracted from {filename}")

            else:

                print(f"No extractable text found in {filename}")

        except Exception as e:

            print(f"Error reading PDF {filename}: {e}")

            continue

    else:

        continue

    # =================================================
    # SKIP EMPTY FILES
    # =================================================

    if not content.strip():

        print(f"Skipping empty file: {filename}")

        continue

    # =================================================
    # CHUNKING
    # =================================================

    words = content.split()

    chunk_size = 500

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(
            words[i:i + chunk_size]
        )

        all_chunks.append(chunk)

        all_sources.append(filename)

        stored_data.append({
            "chunk": chunk,
            "source": filename
        })

# =====================================================
# CHECK IF CHUNKS EXIST
# =====================================================

if not all_chunks:

    print("No valid text found for indexing.")

    exit()

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

print("Creating embeddings...")

embeddings = model.encode(all_chunks)

embeddings = np.array(
    embeddings,
    dtype="float32"
)

# =====================================================
# CREATE QDRANT COLLECTION
# =====================================================

dimension = embeddings.shape[1]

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

# =====================================================
# SAVE METADATA
# =====================================================

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        stored_data,
        file,
        ensure_ascii=False,
        indent=2
    )

# =====================================================
# SUCCESS MESSAGE
# =====================================================

print("===================================")
print("INDEX CREATED SUCCESSFULLY")
print(f"Total Chunks: {len(all_chunks)}")
print("Qdrant collection saved")
print("metadata.json saved")
print("===================================")
