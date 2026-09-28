import asyncio, time, hashlib, json, sqlite3
from pathlib import Path
from typing import Any, Optional
import httpx
from app.config import settings

class RateLimiter:
    def __init__(self, per_minute: int):
        self.min_interval = 60.0 / max(1, per_minute)
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait(self):
        async with self._lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self._last)
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()

limiter = RateLimiter(settings.rate_limit_per_minute)

def init_db():
    Path(settings.database_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(settings.database_path)
    con.executescript('''
    CREATE TABLE IF NOT EXISTS api_cache (
      cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, expires_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS market_snapshots (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      captured_at TEXT NOT NULL,
      role TEXT NOT NULL,
      location TEXT,
      job_count INTEGER NOT NULL,
      avg_salary REAL,
      skills_json TEXT
    );
    CREATE TABLE IF NOT EXISTS sync_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
      details TEXT
    );
    CREATE TABLE IF NOT EXISTS feedback (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL,
      recommendation_key TEXT NOT NULL,
      accepted INTEGER,
      rating INTEGER,
      comment TEXT
    );
    ''')
    con.commit()
    con.close()

def cache_get(key: str):
    con = sqlite3.connect(settings.database_path)
    row = con.execute("SELECT payload, expires_at FROM api_cache WHERE cache_key=?", (key,)).fetchone()
    con.close()
    if not row:
        return None, False
    try:
        payload = json.loads(row[0])
    except Exception:
        return None, False
    return payload, row[1] >= time.time()

def cache_set(key: str, payload: Any, ttl: int | None = None):
    ttl = settings.cache_ttl_seconds if ttl is None else ttl
    con = sqlite3.connect(settings.database_path)
    con.execute(
        "INSERT OR REPLACE INTO api_cache(cache_key,payload,expires_at) VALUES(?,?,?)",
        (key, json.dumps(payload), time.time() + ttl)
    )
    con.commit(); con.close()

def cache_key(url: str, params: dict, headers: dict | None = None):
    raw = json.dumps([url, params, headers or {}], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()

async def get_json(url: str, params: dict | None = None, headers: dict | None = None,
                   retries: int | None = None):
    params = params or {}
    headers = headers or {}
    key = cache_key(url, params, headers)
    cached, fresh = cache_get(key)
    if fresh:
        return cached

    retries = settings.max_retries if retries is None else retries
    last_error = None
    for attempt in range(retries):
        await limiter.wait()
        try:
            async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
                r = await client.get(url, params=params, headers=headers)
            if r.status_code == 429:
                await asyncio.sleep(min(2 ** attempt, 8))
                continue
            r.raise_for_status()
            data = r.json()
            cache_set(key, data)
            return data
        except Exception as exc:
            last_error = exc
            await asyncio.sleep(min(2 ** attempt, 8))

    stale, _ = cache_get(key)
    if stale is not None:
        return stale
    raise RuntimeError(f"External API unavailable: {last_error}")
