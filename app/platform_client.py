import logging
import re

import httpx

from app.config import settings

logger = logging.getLogger("platform-ai.platform")

ALLOWED_HTTP_METHODS = frozenset({"GET"})

LIVE_QUERY_KEYWORDS = {
    "status", "offline", "online", "inactive", "active", "summary", "count",
    "how many", "my device", "my devices", "my meter", "my meters", "last seen",
    "latest", "reading", "readings", "data", "not updating", "not working",
    "connection", "connections", "application", "applications", "eui",
    "gateway", "gateways", "tenant",
}


def needs_live_context(message: str) -> bool:
    lower = message.lower()
    if any(kw in lower for kw in LIVE_QUERY_KEYWORDS):
        return True
    if re.search(r"\b[0-9a-fA-F]{16}\b", message):
        return True
    return False


def _extract_search_term(message: str) -> str:
    eui_match = re.search(r"\b([0-9a-fA-F]{16})\b", message)
    if eui_match:
        return eui_match.group(1)
    quoted = re.search(r'["\']([^"\']{2,40})["\']', message)
    if quoted:
        return quoted.group(1).strip()
    return ""


async def _readonly_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict[str, str],
    params: dict | None = None,
) -> httpx.Response:
    """Strictly enforce read-only GET requests to platform APIs."""
    normalized = method.upper().strip()
    if normalized not in ALLOWED_HTTP_METHODS:
        raise PermissionError(f"HTTP method '{normalized}' is forbidden; platform-ai is strictly read-only.")
    return await client.get(url, headers=headers, params=params)


async def fetch_live_context(
    message: str,
    auth_header: str | None,
    tenant_id: str | None = None,
    tenant_name: str | None = None,
    is_main_tenant: bool = False,
) -> str:
    """Fetch strictly read-only, tenant-scoped context from platform API using user's JWT."""
    if not settings.platform_api_url or not auth_header or not needs_live_context(message):
        return ""

    base_url = settings.platform_api_url.rstrip("/")
    headers = {"Authorization": auth_header, "Accept": "application/json"}
    parts: list[str] = []

    scoped_tenant_id = tenant_id if (tenant_id and not is_main_tenant) else None
    if tenant_name or scoped_tenant_id:
        scope_label = f"{tenant_name or 'Selected Tenant'}"
        if scoped_tenant_id:
            scope_label += f" (tenantId={scoped_tenant_id})"
        elif is_main_tenant:
            scope_label += " (Main/Global view)"
        parts.append(f"Active Scope: {scope_label}")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            summary_params = {"tenantId": scoped_tenant_id} if scoped_tenant_id else {}
            summary_resp = await _readonly_request(
                client, "GET", f"{base_url}/api/devices-summary", headers, params=summary_params or None
            )
            if summary_resp.status_code == 200:
                total_summary = summary_resp.json() or {}
                gw_params = {**summary_params, "assetType": "ASSET_TYPE_GATEWAY"}
                gw_resp = await _readonly_request(
                    client, "GET", f"{base_url}/api/devices-summary", headers, params=gw_params
                )
                if gw_resp.status_code == 200:
                    gw_summary = gw_resp.json() or {}
                    end_devices = {
                        "totalCount": (total_summary.get("totalCount") or 0) - (gw_summary.get("totalCount") or 0),
                        "onlineCount": (total_summary.get("onlineCount") or 0) - (gw_summary.get("onlineCount") or 0),
                        "offlineCount": (total_summary.get("offlineCount") or 0) - (gw_summary.get("offlineCount") or 0),
                        "neverSeenCount": (total_summary.get("neverSeenCount") or 0) - (gw_summary.get("neverSeenCount") or 0),
                    }
                    parts.append(f"End-devices summary: {end_devices}")
                    parts.append(f"Gateways summary: {gw_summary}")
                else:
                    parts.append(f"Devices summary: {total_summary}")

            search_term = _extract_search_term(message)
            lower = message.lower()

            if re.fullmatch(r"[0-9a-fA-F]{16}", search_term):
                dev_resp = await _readonly_request(
                    client, "GET", f"{base_url}/api/devices-by-eui/{search_term}", headers
                )
                if dev_resp.status_code == 200:
                    dev_data = dev_resp.json()
                    parts.append(f"Matched device by EUI: {str(dev_data)[:800]}")
                    dev_id = dev_data.get("device", {}).get("id") or dev_data.get("id")
                    if dev_id:
                        latest = await _readonly_request(
                            client, "GET", f"{base_url}/api/data/devices/{dev_id}/latest", headers
                        )
                        if latest.status_code == 200:
                            parts.append(f"Latest telemetry: {str(latest.json())[:800]}")
            elif search_term or any(w in lower for w in ("device", "meter", "offline", "reading")):
                params: dict[str, object] = {"limit": 5}
                if scoped_tenant_id:
                    params["tenantId"] = scoped_tenant_id
                if search_term:
                    params["search"] = search_term
                devs_resp = await _readonly_request(
                    client, "GET", f"{base_url}/api/devices", headers, params=params
                )
                if devs_resp.status_code == 200:
                    devs = devs_resp.json()
                    items = devs.get("result", [])[:5]
                    compact = [
                        {
                            "id": d.get("id"),
                            "name": d.get("name"),
                            "devEui": d.get("devEui"),
                            "isDisabled": d.get("isDisabled"),
                            "lastSeenAt": d.get("lastSeenAt"),
                        }
                        for d in items
                    ]
                    parts.append(f"Devices sample (total={devs.get('totalCount', len(compact))}): {compact}")

            if "connection" in lower or "meter" in lower:
                conn_params: dict[str, object] = {"limit": 5}
                if scoped_tenant_id:
                    conn_params["tenantId"] = scoped_tenant_id
                conn_resp = await _readonly_request(
                    client, "GET", f"{base_url}/api/connections", headers, params=conn_params
                )
                if conn_resp.status_code == 200:
                    conns = conn_resp.json()
                    parts.append(f"Connections totalCount: {conns.get('totalCount', 0)}")
    except Exception as exc:
        logger.warning("Live platform lookup failed: %s", exc)

    return "\n".join(parts)
