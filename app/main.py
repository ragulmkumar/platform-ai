from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.docs_search import DocsIndex
from app.llm_router import generate_reply

docs_index: DocsIndex | None = None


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
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)


class SourceRef(BaseModel):
    source: str
    title: str


class ChatResponse(BaseModel):
    reply: str
    provider: str
    sources: list[SourceRef]


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "docs_indexed": len(docs_index.chunks) if docs_index else 0,
        "providers": settings.provider_order,
    }


@app.post("/api/ai/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    matches = docs_index.search(req.message, top_k=4) if docs_index else []
    history = [{"role": m.role, "content": m.content} for m in req.history]
    result = await generate_reply(req.message, matches, history)
    return ChatResponse(
        reply=result.reply,
        provider=result.provider,
        sources=[SourceRef(source=d.source, title=d.title) for d in matches],
    )
