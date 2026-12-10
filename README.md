# StudyPilot — AI Student Performance & Study Planning System

A coursework prototype based on the supplied Colab notebook. It combines a Random Forest student-risk estimate, four sequential LangGraph agents, ChromaDB retrieval-augmented learning support, Gemini-generated guidance, and SQLite progress history.

> **Data limitation:** the 2,000 student records are reproducibly generated synthetic demonstration data. The target risk label is heuristic. The model's metrics are not evidence of real-world predictive validity and must not be used for high-impact academic decisions.

## What the system does

1. **Performance Analysis Agent** — uses the notebook's 10-feature Random Forest to estimate risk and asks Gemini to explain strengths, concerns and next steps.
2. **Study Planning Agent** — generates a realistic seven-day plan using the student profile and performance report.
3. **Learning Support Agent** — retrieves up to three relevant learning notes from ChromaDB, then uses Gemini to answer the student's question grounded in that retrieved context.
4. **Progress Monitoring Agent** — reviews the progress update, prior plan and performance analysis and suggests adjustments.

The agents run sequentially in LangGraph: Performance → Planning → Learning Support → Monitoring.

## Architecture

- **GitHub Pages:** static responsive StudyPilot dashboard.
- **Render:** FastAPI service hosting Python, Random Forest, LangGraph, ChromaDB and SQLite.
- **Gemini:** server-side API integration. The API key is never stored in the frontend or repository.
- **Persistent Render disk:** stores the generated dataset, trained model, ChromaDB collection and SQLite progress log under `/var/data`.

GitHub Pages cannot execute Python or host the ML/agent runtime on its own. The Pages frontend calls the Render API, so both deployments are required.

## Deploy

### 1. GitHub Pages
1. Open repository **Settings → Pages**.
2. Under Build and deployment, choose **GitHub Actions** as the source.
3. The workflow at `.github/workflows/pages.yml` publishes the site on pushes to `main`.
4. Site URL: https://saryupujari.github.io/AI_Student_Planner/

### 2. Render
1. In Render, choose **New → Blueprint** and connect `saryupujari/AI_Student_Planner`.
2. Render reads `render.yaml` and creates the API service with a persistent data disk.
3. Add `GOOGLE_API_KEY` as a secret environment variable in Render. Use a newly generated key; do not reuse a key previously exposed in notebook/chat content.
4. Keep `GEMINI_MODEL=gemini-flash-lite-latest` unless you intentionally change the model.
5. Wait for the first startup to finish. ChromaDB may need to download its default MiniLM embedding model on first boot.

### 3. Connect the dashboard
1. Open the GitHub Pages URL.
2. Click **API settings**.
3. Enter the Render service base URL, for example `https://ai-student-planner-api.onrender.com`.
4. Save and connect. The dashboard reads health and student records from the API.

## API endpoints

- `GET /` — service information
- `GET /health` — component readiness and model metrics
- `GET /students` — demonstration student list
- `POST /run` — executes all four agents
- `POST /progress` — saves a progress update
- `GET /progress/{student_id}` — retrieves saved progress
- `GET /docs` — interactive API documentation

Example request body for `POST /run`:

```json
{
  "student_id": "S0001",
  "question": "How can I catch up without burning out?",
  "progress_update": "Completed two study sessions and one assignment draft."
}
```

## Local backend development

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"  # Windows PowerShell: $env:GOOGLE_API_KEY="your-key"
uvicorn main:app --reload
```

The first startup generates the same seeded synthetic dataset as the notebook, trains and saves the Random Forest model, initialises ChromaDB, and prepares the LangGraph workflow.

## Responsible use and privacy

This is an educational prototype, not a validated student assessment product. Predictions are uncertain estimates based on synthetic data. Do not enter real student personal or special-category data. Do not use the outputs for admissions, grading, disciplinary action, or other consequential decisions.
