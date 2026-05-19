# Qdrant Vector Store

The project now stores document embeddings in a Qdrant collection instead of a FAISS index file.

Install dependency:

```powershell
pip install qdrant-client
```

Build the collection from `data/`:

```powershell
python build_index.py
```

Default collection:

```text
file_assistant_documents
```

Default local storage:

```text
qdrant_storage
```

For a production Qdrant server, set:

```powershell
$env:QDRANT_URL="http://localhost:6333"
$env:QDRANT_COLLECTION="file_assistant_documents"
```

For Qdrant Cloud, also set:

```powershell
$env:QDRANT_API_KEY="your-api-key"
```

MCP tools:

```text
build_qdrant_index(path="C:/path/to/file.txt")
search_qdrant_index(query="your question")
index_directory(path="C:/path/to/documents")
start_background_index_directory(path="C:/path/to/documents")
```
