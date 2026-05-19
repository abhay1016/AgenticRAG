# FastAPI Backend

Final architecture:

```text
Frontend Streamlit
-> FastAPI
-> Celery workers
-> Qdrant
-> LLM
```

Start the backend:

```powershell
python -m uvicorn api:app --reload --port 8000
```

Start the frontend:

```powershell
streamlit run app.py
```

Optional frontend API URL:

```powershell
$env:API_BASE_URL="http://localhost:8000"
```

Important production secrets:

```powershell
$env:JWT_SECRET="replace-with-a-long-random-secret"
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_BASE_URL="your-openai-compatible-base-url"
```

Main APIs:

```text
POST /auth/signup
POST /auth/login
GET  /me
POST /chat
GET  /documents
POST /index/background
GET  /tasks/{task_id}
GET  /health
```
