"""Carregamento de arquivos com detecção de linguagem para o pipeline RAG."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

# Mapa extensão → linguagem para splitter semântico
EXT_TO_LANG = {
    ".py": "python",
    ".ts": "ts",
    ".tsx": "ts",
    ".js": "js",
    ".jsx": "js",
    ".html": "html",
    ".md": "markdown",
    ".rst": "markdown",
    ".sol": "sol",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "csharp",
    ".go": "go",
    ".java": "java",
    ".rb": "ruby",
    ".rs": "rust",
    ".scala": "scala",
    ".swift": "swift",
    ".kt": "kotlin",
    ".ex": "elixir",
    ".lua": "lua",
    ".pl": "perl",
}

# Extensões suportadas para indexação
SUPPORTED_EXT = set(EXT_TO_LANG.keys()) | {
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".env", ".txt", ".sh", ".bash", ".zsh",
    ".dockerfile", ".dockerignore", ".gitignore",
    ".sql", ".graphql", ".proto",
}

# Diretórios a ignorar
IGNORE_DIRS = {
    "node_modules", ".venv", "venv", "__pycache__", ".git",
    "dist", "build", ".next", ".nuxt", "coverage", ".pytest_cache",
    ".ruff_cache", "chroma_db", "sessions", "models",
}


def load_files(directory: Path, use_gitignore: bool = True) -> list[Document]:
    """
    Carrega todos os arquivos suportados de um diretório como Documents LangChain.
    Cada arquivo vira um Document com metadados de source, language e extension.
    """
    import pathspec

    spec = None
    if use_gitignore:
        gitignore = directory / ".gitignore"
        if gitignore.exists():
            spec = pathspec.PathSpec.from_lines(
                "gitignore", gitignore.read_text().splitlines()
            )

    docs: list[Document] = []
    for f in sorted(directory.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(directory)
        # Ignora diretórios bloqueados
        if any(part in IGNORE_DIRS for part in rel.parts):
            continue
        # Verifica extensão
        if f.suffix.lower() not in SUPPORTED_EXT:
            continue
        # Respeita .gitignore
        if spec and spec.match_file(str(rel)):
            continue
        # Ignora arquivos muito grandes (>500KB)
        if f.stat().st_size > 500_000:
            continue

        try:
            content = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        if not content.strip():
            continue

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": str(f),
                    "relative_path": str(rel),
                    "language": EXT_TO_LANG.get(f.suffix.lower(), "text"),
                    "extension": f.suffix.lower(),
                    "filename": f.name,
                },
            )
        )

    return docs
