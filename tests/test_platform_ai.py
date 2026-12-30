import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from app.config import settings
from app.docs_search import DocChunk
from app.llm_router import _call_gemini, generate_reply
from app.main import RATE_LIMIT_MAX_REQ, _check_rate_limit, _rate_buckets
from app.platform_client import _readonly_request, fetch_live_context


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class TestReadOnlyEnforcement(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_write_http_methods(self):
        client = MagicMock()
        for method in ("POST", "PUT", "PATCH", "DELETE", "post", "delete"):
            with self.assertRaises(PermissionError):
                await _readonly_request(
                    client, method, "http://platform:8020/api/devices", {}
                )
        client.get.assert_not_called()

    async def test_allows_get_method(self):
        client = MagicMock()
        client.get = AsyncMock(return_value=FakeResponse(200, {"totalCount": 5}))
        resp = await _readonly_request(
            client, "GET", "http://platform:8020/api/devices-summary", {"Authorization": "Bearer t"}
        )
        self.assertEqual(resp.status_code, 200)
        client.get.assert_awaited_once()


class TestTenantScopedLiveContext(unittest.IsolatedAsyncioTestCase):
    async def test_scopes_queries_by_selected_tenant(self):
        captured_calls = []

        async def fake_get(url, headers=None, params=None):
            captured_calls.append((url, params))
            if url.endswith("/api/devices-summary"):
                if params and params.get("assetType") == "ASSET_TYPE_GATEWAY":
                    return FakeResponse(200, {"totalCount": 2, "onlineCount": 2, "offlineCount": 0, "neverSeenCount": 0})
                return FakeResponse(200, {"totalCount": 12, "onlineCount": 10, "offlineCount": 2, "neverSeenCount": 0})
            if url.endswith("/api/devices"):
                return FakeResponse(200, {"totalCount": 12, "result": [{"id": "d1", "name": "Meter-1"}]})
            return FakeResponse(200, {})

        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=fake_get)

        with patch.object(settings, "platform_api_url", "http://platform:8020"), \
             patch("app.platform_client.httpx.AsyncClient", return_value=mock_client):
            ctx = await fetch_live_context(
                "How many devices are online or offline?",
                "Bearer test-jwt",
                tenant_id="tenant-uuid-123",
                tenant_name="CMWSSB",
                is_main_tenant=False,
            )

        self.assertIn("CMWSSB (tenantId=tenant-uuid-123)", ctx)
        self.assertIn("'onlineCount': 8", ctx)
        self.assertIn("'offlineCount': 2", ctx)
        for _, params in captured_calls:
            self.assertIsNotNone(params)
            self.assertEqual(params.get("tenantId"), "tenant-uuid-123")

    async def test_main_tenant_omits_tenant_id_filter(self):
        captured_calls = []

        async def fake_get(url, headers=None, params=None):
            captured_calls.append((url, params))
            return FakeResponse(200, {"totalCount": 100, "onlineCount": 80, "offlineCount": 20, "neverSeenCount": 0})

        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=fake_get)

        with patch.object(settings, "platform_api_url", "http://platform:8020"), \
             patch("app.platform_client.httpx.AsyncClient", return_value=mock_client):
            ctx = await fetch_live_context(
                "How many devices are online?",
                "Bearer test-jwt",
                tenant_id="main-uuid",
                tenant_name="Adarko",
                is_main_tenant=True,
            )

        self.assertIn("Adarko (Main/Global view)", ctx)
        for _, params in captured_calls:
            if params:
                self.assertNotIn("tenantId", params)

    async def test_skips_live_lookup_without_auth_or_non_live_query(self):
        with patch.object(settings, "platform_api_url", "http://platform:8020"):
            self.assertEqual(await fetch_live_context("How many devices?", None), "")
            self.assertEqual(await fetch_live_context("How do I create an API key?", "Bearer jwt"), "")


class TestLLMFallback(unittest.IsolatedAsyncioTestCase):
    async def test_falls_back_to_gemini_then_local_docs(self):
        sample_docs = [
            DocChunk(source="devices/create.md", title="Create New Device", content="Click + New Device", tokens={"device"})
        ]
        with patch.object(settings, "llm_priority", "groq,gemini"), \
             patch("app.llm_router._call_groq", new=AsyncMock(side_effect=RuntimeError("groq down"))), \
             patch("app.llm_router._call_gemini", new=AsyncMock(return_value="Gemini answer")):
            res = await generate_reply("How to create device?", sample_docs, [])
            self.assertEqual(res.provider, "gemini")
            self.assertEqual(res.reply, "Gemini answer")

        with patch.object(settings, "llm_priority", "groq,gemini"), \
             patch("app.llm_router._call_groq", new=AsyncMock(side_effect=RuntimeError("groq down"))), \
             patch("app.llm_router._call_gemini", new=AsyncMock(side_effect=RuntimeError("gemini down"))):
            res = await generate_reply("How to create device?", sample_docs, [])
            self.assertEqual(res.provider, "local-docs")
            self.assertIn("Create New Device", res.reply)


class TestSecurityHardening(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_uses_header_not_url_query_key(self):
        captured = {}

        async def fake_post(url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.json = MagicMock(
                return_value={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
            )
            return resp

        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(side_effect=fake_post)

        with patch.object(settings, "gemini_api_key", "secret-gemini-key"), \
             patch("app.llm_router.httpx.AsyncClient", return_value=mock_client):
            out = await _call_gemini([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

        self.assertEqual(out, "ok")
        self.assertNotIn("secret-gemini-key", captured["url"])
        self.assertEqual(captured["headers"].get("x-goog-api-key"), "secret-gemini-key")

    def test_rate_limit_blocks_excess_requests(self):
        _rate_buckets.clear()
        for _ in range(RATE_LIMIT_MAX_REQ):
            _check_rate_limit("10.0.0.99")
        with self.assertRaises(HTTPException) as ctx:
            _check_rate_limit("10.0.0.99")
        self.assertEqual(ctx.exception.status_code, 429)


if __name__ == "__main__":
    unittest.main()
