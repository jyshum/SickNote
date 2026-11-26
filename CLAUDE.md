# SickNote

Hackathon project: cough-audio classifier (healthy vs. abnormal). FastAPI + PyTorch API, Next.js frontend.
`README.md` covers the architecture, API contract, model and deploy. Read the sections you need, not the whole file.
Frontend rules are in `frontend/CLAUDE.md`.

## Commands
```
uvicorn api.main:app --reload --port 8000   # API
cd frontend && npm run dev                  # frontend
pytest tests/                               # tests
```

## Constraints
- API runs on Railway with tight RAM. Don't add heavy deps to the API (pandas and sklearn were removed for this reason).
- This is a screening demo, not a diagnosis. Keep that disclaimer in the UI.
