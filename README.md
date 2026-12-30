# Adarko Platform AI (`platform-ai`)

Isolated, toggleable AI support assistant microservice for the Adarko IoT & Utility Metering Platform.

## Features
- **Docs-Grounded Answers:** Indexes markdown documentation from `platform-docs` in memory (zero extra database or GPU required).
- **Multi-Provider LLM Routing & Fallback:** Uses **Groq** as primary, **Gemini** as secondary fallback, and **local documentation snippets** as a guaranteed final fallback.
- **TOML Configuration:** Follows the same `PLATFORM_AI_CONFIG` TOML pattern used across `platform-docker` services (`development.toml` / `production.toml`).
- **Easy Toggle:** Runs under Docker Compose `profiles: ["ai"]` so it can be enabled or disabled without affecting core services.

## Endpoints
- `GET /healthz` — Service health, indexed doc count, and active provider order.
- `POST /api/ai/chat` — Accepts `{"message": "...", "history": [...]}` and returns `{"reply": "...", "provider": "...", "sources": [...]}`.

## Configuration
Copy `etc/platform-ai.toml.example` to `etc/platform-ai.toml` (or mount via `platform-docker/configuration/platform-ai/`) and set your API keys:

```bash
cp etc/platform-ai.toml.example etc/platform-ai.toml
```

## Running with `platform-docker`
From `platform-docker`:

```bash
# Start with AI assistant enabled
docker compose -f docker-compose-dev.yml --profile ai up -d

# Disable AI assistant
docker compose -f docker-compose-dev.yml stop platform-ai
```
