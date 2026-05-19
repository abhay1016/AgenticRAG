# Background Indexing

This project uses Celery with Redis for non-blocking indexing.

Start Redis first:

```powershell
redis-server
```

Start the Celery worker:

```powershell
python -m celery -A tasks worker --loglevel=info --pool=solo
```

Then call the MCP tool:

```text
start_background_index_directory(path="C:/path/to/documents")
```

Check progress:

```text
get_background_task_status(task_id="...")
```

Default Redis URL:

```text
redis://localhost:6379/0
```

Override it with:

```powershell
$env:REDIS_URL="redis://localhost:6379/0"
```
