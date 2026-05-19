# RAG AI Assistant API

A powerful Retrieval-Augmented Generation (RAG) AI Assistant built with FastAPI, Qdrant, and advanced NLP models. This project provides a multi-agent conversational AI system that can retrieve, analyze, and respond to user queries with context from indexed documents.

## Features

🚀 **Core Features:**
- **Multi-Agent Architecture** - Specialized agents for planning, retrieval, and summarization
- **Retrieval-Augmented Generation (RAG)** - Combines document retrieval with LLM responses
- **Vector Search** - Fast semantic search using Qdrant vector database
- **Hybrid Search** - Combines BM25 keyword search with semantic search
- **Background Indexing** - Asynchronous document indexing with Celery
- **Streaming Responses** - Real-time chat responses with streaming
- **User Authentication** - JWT-based authentication system
- **Conversation Memory** - FAISS-based memory for conversation context
- **Multiple Document Types** - Support for PDF, TXT, and other document formats
- **Model Context Protocol (MCP)** - Expose AI assistant capabilities to MCP-compatible clients
- **MCP Tools** - Document indexing, search, memory management, and more through MCP interface

## Tech Stack

- **Framework:** FastAPI with Uvicorn
- **Vector Database:** Qdrant
- **Embeddings:** Sentence Transformers (all-MiniLM-L6-v2)
- **Reranking:** Cross-Encoder (ms-marco-MiniLM-L-6-v2)
- **Search:** BM25 + Semantic Search
- **Memory:** FAISS + JSON
- **LLM:** Groq API (with OpenAI compatibility)
- **Task Queue:** Celery with Redis
- **Authentication:** JWT
- **Database:** SQLite + Qdrant

## Installation

### Prerequisites
- Python 3.10+
- Conda (optional but recommended)
- Redis (for Celery task queue)

### Setup Steps

1. **Clone or Download the Project**
```bash
cd mcp-file-assistant
```

2. **Create and Activate Conda Environment**
```bash
conda create -n mclearn python=3.10
conda activate mclearn
```

3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure Environment Variables**
Create a `.env` file in the project root:
```env
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key
OPENAI_BASE_URL=https://api.groq.com/openai/
OPENAI_API_KEY=your_groq_api_key

# Qdrant Configuration
QDRANT_PATH=./qdrant_storage
QDRANT_COLLECTION=file_assistant_documents

# Optional: For remote Qdrant
# QDRANT_URL=http://localhost:6333
# QDRANT_API_KEY=your_api_key

# HuggingFace Token (optional, for higher rate limits)
HF_TOKEN=your_hf_token
```

## Running the Project

### Start the API Server

```bash
python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Server will be available at: **http://127.0.0.1:8000**

### Access the Documentation

- **Swagger UI (Interactive):** http://127.0.0.1:8000/docs
- **ReDoc (Alternative):** http://127.0.0.1:8000/redoc
- **OpenAPI JSON:** http://127.0.0.1:8000/openapi.json

### Start Celery Worker (Optional)

For background indexing tasks:
```bash
celery -A tasks worker --loglevel=info
```

### Run the MCP Server (Optional)

The project includes a **Model Context Protocol (MCP) Server** that exposes the file assistant functionality to MCP-compatible clients (like Claude, IDEs, and other applications).

#### Start the MCP Server
```bash
python server.py
```

The MCP server runs in stdio mode and provides powerful tools for AI assistants to interact with your document index and RAG system.

#### MCP Server Features

The MCP server provides the following tools:

##### 1. **File System Access**
- Browse and read files from the computer
- Search for specific files and content
- Get file metadata and information

##### 2. **Document Indexing**
- Index PDF, text, and other document formats
- Manage document collections
- Track indexing status and progress

##### 3. **Memory Management**
- Store and retrieve conversation memory
- Query relevant memories for context
- Persist conversation history

##### 4. **Search & Retrieval**
- Semantic search across indexed documents
- Keyword-based search with BM25
- Hybrid search combining both methods

##### 5. **AI Agent Functions**
- Multi-agent planning and execution
- Document summarization
- Query analysis and routing

#### MCP Tools Available

The MCP server exposes these tools:

1. **index_pdf_file** - Index a PDF document
2. **index_text_file** - Index a text file
3. **index_directory** - Index all documents in a directory
4. **search_documents** - Search indexed documents
5. **list_indexed_documents** - List all indexed content
6. **add_to_conversation_memory** - Store conversation context
7. **get_relevant_memories** - Retrieve relevant past conversations
8. **query_with_context** - Query with full RAG context

#### Using MCP with Claude Desktop

To integrate with Claude Desktop, add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "file-assistant": {
      "command": "python",
      "args": ["path/to/server.py"]
    }
  }
}
```

#### MCP Server Configuration

The MCP server automatically:
- Initializes the Qdrant vector database
- Loads conversation memory from disk
- Sets up embeddings and reranker models
- Prepares all indexing and search tools

#### Example MCP Usage

When connected to an MCP client like Claude:

```
Claude: "Index the documents in my data folder"
→ Server executes: index_directory("./data")
→ Documents are processed and stored in Qdrant
→ Response with indexed document count and status

Claude: "Search for information about machine learning"
→ Server executes: search_documents("machine learning")
→ Returns relevant chunks from indexed documents

Claude: "Remember that the user prefers technical answers"
→ Server executes: add_to_conversation_memory(...)
→ Context is stored for future conversations
```

## API Endpoints

### Health Check
```http
GET /health
```
Check API and Qdrant collection status.

**Response:**
```json
{
  "status": "ok",
  "qdrant_collection": "file_assistant_documents",
  "qdrant_ready": true
}
```

### Authentication

#### Sign Up
```http
POST /auth/signup
Content-Type: application/json

{
  "username": "user123",
  "password": "password123"
}
```

#### Login
```http
POST /auth/login
Content-Type: application/json

{
  "username": "user123",
  "password": "password123"
}
```

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "username": "user123"
}
```

#### Get Current User
```http
GET /me
Authorization: Bearer <access_token>
```

### Chat & RAG

#### Stream Chat Response
```http
POST /chat/stream
Content-Type: application/json
Authorization: Bearer <access_token>

{
  "query": "What is machine learning?"
}
```

Returns streaming response with RAG context.

### Document Management

#### List Indexed Documents
```http
GET /documents
Authorization: Bearer <access_token>
```

**Response:**
```json
[
  {
    "id": "doc_1",
    "source": "path/to/document.pdf",
    "chunks": 45
  }
]
```

### Indexing

#### Start Background Index
```http
POST /index/background
Content-Type: application/json
Authorization: Bearer <access_token>

{
  "path": "/path/to/documents"
}
```

#### Check Task Status
```http
GET /tasks/{task_id}
Authorization: Bearer <access_token>
```

**Response:**
```json
{
  "task_id": "abc123",
  "status": "processing",
  "progress": 75
}
```

## Project Structure

```
mcp-file-assistant/
├── api.py                 # FastAPI application & REST endpoints
├── server.py             # MCP server & memory management (Model Context Protocol)
├── ai_service.py         # AI/LLM services & multi-agent system
├── qdrant_store.py       # Qdrant vector database operations
├── auth.py               # Authentication & JWT tokens
├── tasks.py              # Celery tasks for background jobs
├── build_index.py        # Document indexing utilities
├── requirements.txt      # Python dependencies
├── data/                 # Sample documents
│   ├── article.txt
│   ├── ml_notes.txt
│   └── rag_guide.txt
├── qdrant_storage/       # Local Qdrant database
│   ├── collection/
│   ├── meta.json
│   └── .lock
├── memory.json           # Conversation memory storage
├── memory.index          # FAISS index for memory
└── README.md             # Project documentation
```

## Usage Examples

### Using Python Requests

```python
import requests

BASE_URL = "http://127.0.0.1:8000"

# Sign up
response = requests.post(f"{BASE_URL}/auth/signup", json={
    "username": "myuser",
    "password": "mypassword"
})

# Login
login_response = requests.post(f"{BASE_URL}/auth/login", json={
    "username": "myuser",
    "password": "mypassword"
})
token = login_response.json()["access_token"]

# Chat
headers = {"Authorization": f"Bearer {token}"}
response = requests.post(f"{BASE_URL}/chat/stream", json={
    "query": "Explain RAG in simple terms"
}, headers=headers, stream=True)

for chunk in response.iter_content(decode_unicode=True):
    print(chunk, end="", flush=True)
```

### Using cURL

```bash
# Health check
curl http://127.0.0.1:8000/health

# Login
curl -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"user123","password":"pass123"}'

# Chat (requires token)
curl -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -d '{"query":"What is AI?"}'
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Groq API key for LLM access | Required |
| `OPENAI_BASE_URL` | Base URL for LLM API | https://api.groq.com/openai/ |
| `QDRANT_PATH` | Path to local Qdrant storage | ./qdrant_storage |
| `QDRANT_COLLECTION` | Qdrant collection name | file_assistant_documents |
| `QDRANT_URL` | Remote Qdrant server URL | Optional |
| `QDRANT_API_KEY` | Remote Qdrant API key | Optional |
| `HF_TOKEN` | HuggingFace token | Optional |

### Qdrant Configuration

The project uses a local Qdrant instance by default. For production:

1. **Use Remote Qdrant:**
```env
QDRANT_URL=http://your.qdrant.server:6333
QDRANT_API_KEY=your_api_key
```

2. **Docker Qdrant:**
```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Troubleshooting

### Qdrant Lock Error
If you encounter "Storage folder is already accessed by another instance":
1. Stop the running server
2. Delete `.lock` file: `rm qdrant_storage/.lock`
3. Restart the server

### Memory Issues
- Reduce chunk size in indexing
- Clear old conversation memory: `rm memory.json`

### LLM Rate Limits
- Set `HF_TOKEN` environment variable for higher limits
- Implement request throttling

## Performance Tips

1. **Use Remote Qdrant** for production deployments
2. **Enable Redis Caching** for frequently accessed documents
3. **Batch Indexing** for large document collections
4. **Tune Search Parameters** for accuracy vs speed tradeoff
5. **Enable Streaming** for faster perceived response times

## Security Considerations

- ✅ JWT-based authentication implemented
- ✅ Password hashing recommended (implement bcrypt)
- ⚠️  Use HTTPS in production
- ⚠️  Implement rate limiting
- ⚠️  Validate and sanitize user inputs
- ⚠️  Use environment variables for secrets

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is provided as-is for educational and commercial use.

## Support

For issues, questions, or feature requests, please refer to the documentation or contact the development team.

---

## API Response Examples

### Successful Chat Response
```json
{
  "query": "What is machine learning?",
  "response": "Machine learning is a subset of artificial intelligence...",
  "sources": [
    {
      "document": "ml_notes.txt",
      "relevance": 0.92
    }
  ]
}
```

### Error Response
```json
{
  "detail": "Invalid authentication credentials"
}
```

## Quick Start Checklist

- [ ] Install Python 3.10+
- [ ] Create conda environment
- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Copy `.env.example` to `.env` and fill in your API keys
- [ ] Start server (`python -m uvicorn api:app --reload`)
- [ ] Access Swagger UI at http://127.0.0.1:8000/docs
- [ ] Create account and start chatting!

## GitHub Repository Setup

### Files to Include in GitHub ✅
```
api.py
server.py
ai_service.py
qdrant_store.py
auth.py
tasks.py
build_index.py
requirements.txt
README.md
.gitignore
.env.example
LICENSE
data/
```

### Files to Exclude from GitHub ❌
```
.env                    # Contains your API keys and secrets
qdrant_storage/        # Local database (rebuilt on first run)
memory.json            # Conversation history
memory.index           # FAISS index
__pycache__/           # Python cache files
venv/ or env/          # Virtual environment
.vscode/               # IDE settings
*.lock                 # Lock files
```

### Initial GitHub Push Steps
```bash
# Initialize git repository
git init

# Add all files (respects .gitignore)
git add .

# Commit
git commit -m "Initial commit: RAG AI Assistant with MCP"

# Add remote repository
git remote add origin https://github.com/yourusername/your-repo-name.git

# Push to GitHub
git branch -M main
git push -u origin main
```

---

**Happy Coding! 🚀**
