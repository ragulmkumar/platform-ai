from collections import defaultdict, deque
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.docs_search import DocsIndex
from app.llm_router import generate_reply
from app.platform_client import fetch_live_context

docs_index: DocsIndex | None = None
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
RATE_LIMIT_MAX_REQ = 20
RATE_LIMIT_WINDOW_SEC = 60.0


def _check_rate_limit(client_key: str) -> None:
    now = time.monotonic()
    bucket = _rate_buckets[client_key]
    while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQ:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
    bucket.append(now)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global docs_index
    docs_index = DocsIndex(settings.docs_dir)
    yield


app = FastAPI(title="Adarko Platform AI Assistant", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str = Field(..., max_length=20)
    content: str = Field(..., max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    tenant_id: str | None = Field(default=None, max_length=64)
    tenant_name: str | None = Field(default=None, max_length=120)
    is_main_tenant: bool = False


class SourceRef(BaseModel):
    source: str
    title: str


class ChatResponse(BaseModel):
    reply: str
    provider: str
    used_live_context: bool = False
    sources: list[SourceRef]


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "docs_indexed": len(docs_index.chunks) if docs_index else 0,
        "providers": settings.provider_order,
        "live_diagnostics": bool(settings.platform_api_url),
    }


@app.post("/api/ai/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)
    matches = docs_index.search(req.message, top_k=4) if docs_index else []
    live_context = await fetch_live_context(
        req.message,
        authorization,
        tenant_id=req.tenant_id,
        tenant_name=req.tenant_name,
        is_main_tenant=req.is_main_tenant,
    )
    history = [{"role": m.role, "content": m.content} for m in req.history]
    result = await generate_reply(req.message, matches, history, live_context)
    return ChatResponse(
        reply=result.reply,
        provider=result.provider,
        used_live_context=bool(live_context),
        sources=[SourceRef(source=d.source, title=d.title) for d in matches],
    )
