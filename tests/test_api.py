import pytest
from httpx import AsyncClient
from app.main import app

@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        resp = await ac.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

@pytest.mark.asyncio
async def test_market_price():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        resp = await ac.get("/market/price")
        assert resp.status_code == 200
        assert "p_market_yes" in resp.json()
