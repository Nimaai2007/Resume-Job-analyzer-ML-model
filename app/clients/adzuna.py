from app.config import settings
from app.core import get_json

class AdzunaClient:
    base = "https://api.adzuna.com/v1/api"

    def _params(self, **kwargs):
        return {
            "app_id": settings.adzuna_app_id,
            "app_key": settings.adzuna_app_key,
            "content-type": "application/json",
            **kwargs,
        }

    def enabled(self):
        return bool(settings.adzuna_app_id and settings.adzuna_app_key)

    async def search_jobs(self, query: str, location: str = "", page: int = 1, limit: int = 20):
        if not self.enabled():
            return {"results": []}
        url = f"{self.base}/jobs/{settings.adzuna_country}/search/{page}"
        return await get_json(url, self._params(what=query, where=location, results_per_page=limit))

    async def salary_history(self, query: str, location: str = ""):
        if not self.enabled():
            return {"month": {}}
        url = f"{self.base}/jobs/{settings.adzuna_country}/history"
        return await get_json(url, self._params(what=query, location0=location) if location else self._params(what=query))

    async def salary_histogram(self, query: str, location: str = ""):
        if not self.enabled():
            return {"histogram": {}}
        url = f"{self.base}/jobs/{settings.adzuna_country}/histogram"
        return await get_json(url, self._params(what=query, location0=location) if location else self._params(what=query))

    async def jobsworth(self, title: str, description: str):
        if not self.enabled():
            return {}
        url = f"{self.base}/jobs/{settings.adzuna_country}/jobsworth"
        return await get_json(url, self._params(title=title, description=description[:4000]))

adzuna = AdzunaClient()
