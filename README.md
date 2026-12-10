# AI Student Performance & Study Planning System

A prototype combining student performance analysis, study planning, retrieval-grounded learning support, and progress monitoring.

The supplied dataset contains synthetic demonstration records. Model predictions and metrics are educational demonstrations, not validated real-world student-risk assessments.

## Architecture
- GitHub Pages: static web frontend.
- Render: FastAPI backend for Python, Random Forest, LangGraph, ChromaDB, Gemini and SQLite.
- Gemini credentials must be configured as backend environment variables and never committed.

GitHub Pages cannot run Python or host the agent workflow by itself; the frontend calls the deployed API.
