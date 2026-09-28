"""Job Trend Analyzer — FastAPI application entry point.

ML-first, offline-capable Resume Intelligence and Job Matching System.
"""

import logging
import sqlite3
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.analyze import router as analyze_router
from app.api.matching import router as matching_router
from app.api.health import router as health_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Job Trend Analyzer",
    version="2.0.0",
    description="AI-powered Resume Intelligence and Job Compatibility Analysis System",
)

# ── Database initialization ──────────────────────────────────────────


def init_db(db_path: str = "data/app.db"):
    """Initialize the SQLite database with required tables."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS analysis_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        request_id TEXT NOT NULL,
        candidate_name TEXT,
        skills_count INTEGER,
        experience_years REAL,
        top_recommendation TEXT,
        top_score REAL
    );
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        recommendation_key TEXT NOT NULL,
        accepted INTEGER,
        rating INTEGER,
        comment TEXT
    );
    """)
    con.commit()
    con.close()


init_db()

# ── Register API routes ──────────────────────────────────────────────

app.include_router(analyze_router, prefix="/api", tags=["Analysis"])
app.include_router(matching_router, prefix="/api", tags=["Matching"])
app.include_router(health_router, prefix="/api", tags=["Health"])


# ── Frontend ─────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the frontend."""
    try:
        return Path("app/static/index.html").read_text(encoding="utf-8")
    except FileNotFoundError:
        return HTMLResponse("<h1>Job Trend Analyzer</h1><p>Frontend not found.</p>")


logger.info("Job Trend Analyzer v2.0 initialized")
