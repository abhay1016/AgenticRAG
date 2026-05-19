# Auth System

The Streamlit app now supports signup, login, and JWT-backed sessions.

Local files:

```text
users.json
```

Passwords are stored with PBKDF2 hashes and random salts.

Set a production JWT secret before running:

```powershell
$env:JWT_SECRET="replace-with-a-long-random-secret"
```

Run the app:

```powershell
streamlit run app.py
```

Current behavior:

```text
signup -> users.json
login -> JWT token in Streamlit session state
logout -> clears session token
```

For production SaaS, replace `users.json` with PostgreSQL or another real user database.
