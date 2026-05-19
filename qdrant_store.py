import os
import uuid
import time

from qdrant_client import QdrantClient, models


QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "file_assistant_documents"
)

QDRANT_PATH = os.getenv(
    "QDRANT_PATH",
    "qdrant_storage"
)


def get_qdrant_client(max_retries=5, retry_delay=2):
    """Initialize Qdrant client with retry logic to handle lock issues."""
    url = os.getenv("QDRANT_URL")

    if url:
        return QdrantClient(
            url=url,
            api_key=os.getenv("QDRANT_API_KEY")
        )

    # Retry logic for local Qdrant storage to handle concurrent access locks
    for attempt in range(max_retries):
        try:
            return QdrantClient(path=QDRANT_PATH)
        except RuntimeError as e:
            if "already accessed by another instance" in str(e):
                if attempt < max_retries - 1:
                    print(f"Qdrant storage locked. Retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    print(f"Failed to connect to Qdrant storage after {max_retries} attempts.")
                    raise
            else:
                raise


def recreate_collection(client, dimension, collection_name=QDRANT_COLLECTION):

    if client.collection_exists(collection_name):

        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=models.Distance.COSINE
        )
    )


def upsert_chunks(
    client,
    chunks,
    sources,
    embeddings,
    collection_name=QDRANT_COLLECTION
):

    points = []

    for index, chunk in enumerate(chunks):

        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{collection_name}:{sources[index]}:{index}"
        ))

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embeddings[index].tolist(),
                payload={
                    "chunk": chunk,
                    "source": sources[index],
                    "chunk_index": index
                }
            )
        )

    client.upsert(
        collection_name=collection_name,
        points=points
    )


def search_chunks(
    client,
    query_embedding,
    limit=3,
    collection_name=QDRANT_COLLECTION,
    source=None
):

    query_filter = None

    if source:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source)
                )
            ]
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_embedding.tolist(),
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    )

    return response.points


def list_sources(client, collection_name=QDRANT_COLLECTION):

    sources = set()
    offset = None

    while True:

        points, offset = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:

            source = point.payload.get("source")

            if source:

                sources.add(source)

        if offset is None:

            break

    return sorted(sources)


def scroll_source_chunks(
    client,
    source,
    collection_name=QDRANT_COLLECTION
):

    points, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source)
                )
            ]
        ),
        limit=100,
        with_payload=True,
        with_vectors=False
    )

    points = sorted(
        points,
        key=lambda point: point.payload.get("chunk_index", 0)
    )

    return points
