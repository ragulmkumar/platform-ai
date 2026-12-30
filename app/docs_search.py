import re
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "how", "what", "why", "when", "where", "can", "i",
    "my", "me", "do", "does", "it", "this", "that", "from", "by", "be", "have",
}


@dataclass
class DocChunk:
    source: str
    title: str
    content: str
    tokens: set[str]


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {w for w in words if len(w) > 1 and w not in STOPWORDS}


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return text


class DocsIndex:
    """Lightweight in-memory keyword index over platform-docs markdown files."""

    def __init__(self, docs_dir: str) -> None:
        self.docs_dir = Path(docs_dir)
        self.chunks: list[DocChunk] = []
        self.reload()

    def reload(self) -> None:
        self.chunks.clear()
        if not self.docs_dir.exists():
            return

        for path in sorted(self.docs_dir.rglob("*.md*")):
            if not path.is_file():
                continue
            raw = _strip_frontmatter(path.read_text(encoding="utf-8", errors="ignore"))
            rel = str(path.relative_to(self.docs_dir))
            sections = re.split(r"\n(?=#{1,3}\s+)", raw)
            for section in sections:
                text = section.strip()
                if len(text) < 30:
                    continue
                first_line = text.splitlines()[0].lstrip("# ").strip()
                self.chunks.append(
                    DocChunk(
                        source=rel,
                        title=first_line[:120],
                        content=text[:2000],
                        tokens=_tokenize(f"{rel} {text}"),
                    )
                )

    def search(self, query: str, top_k: int = 4) -> list[DocChunk]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        scored: list[tuple[float, DocChunk]] = []
        for chunk in self.chunks:
            overlap = q_tokens & chunk.tokens
            if not overlap:
                continue
            # Boost matches in title/source path
            title_tokens = _tokenize(f"{chunk.source} {chunk.title}")
            title_bonus = 1.5 * len(q_tokens & title_tokens)
            score = len(overlap) + title_bonus
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]
