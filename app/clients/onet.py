from app.config import settings
from app.core import get_json

class OnetClient:
    base = "https://api-v2.onetcenter.org"

    def enabled(self):
        return bool(settings.onet_api_key)

    def headers(self):
        return {"X-API-Key": settings.onet_api_key}

    async def search(self, keyword: str):
        if not self.enabled():
            return {"occupation": []}
        return await get_json(f"{self.base}/online/search", {"keyword": keyword}, self.headers())

    async def skills(self, code: str):
        if not self.enabled():
            return {"element": []}
        return await get_json(f"{self.base}/online/occupations/{code}/summary/skills",
                              {"start": 1, "end": 200}, self.headers())

    async def technologies(self, code: str):
        if not self.enabled():
            return {"category": []}
        return await get_json(f"{self.base}/online/occupations/{code}/summary/technology_skills",
                              {"start": 1, "end": 200}, self.headers())

onet = OnetClient()
