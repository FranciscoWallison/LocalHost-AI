"""
ProjectContext — perfil de projeto para suporte contextualizado.

Fluxo:
  ia project load <dir>
    1. Lê manifests (package.json, pyproject.toml, Dockerfile, etc.)
    2. Gera árvore de diretórios
    3. Detecta entry points e arquivos-chave
    4. Gera resumo com LLM (arch analysis condensada)
    5. Indexa no RAG (ChromaDB)
    6. Salva perfil em data/projects/<nome>.json

  ia chat --project <nome>
    1. Carrega perfil do projeto
    2. Monta system prompt com stack, resumo e arquivos-chave
    3. Cada mensagem do usuário → RAG retrieval automático
    4. Injeta chunks relevantes no contexto antes de chamar o LLM
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from ia.config import config


# ---------------------------------------------------------------------------
# Dataclass de perfil
# ---------------------------------------------------------------------------

@dataclass
class ProjectProfile:
    name: str
    directory: str
    tech_stack: list[str]
    summary: str
    key_files: list[str]
    entry_points: list[str]
    rag_collection: str
    system_prompt: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # ---------------------------------------------------------------------------
    # Persistência
    # ---------------------------------------------------------------------------

    def save(self) -> Path:
        """Salva o perfil em data/projects/<nome>.json."""
        profiles_dir = config.base_dir / "data" / "projects"
        profiles_dir.mkdir(parents=True, exist_ok=True)
        path = profiles_dir / f"{self.name}.json"
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def load(name: str) -> "ProjectProfile":
        """Carrega perfil pelo nome. Lança FileNotFoundError se não existe."""
        path = config.base_dir / "data" / "projects" / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Projeto '{name}' não encontrado. Use: ia project load <dir>")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ProjectProfile(**data)

    @staticmethod
    def list_all() -> list[str]:
        """Retorna nomes de todos os projetos carregados."""
        profiles_dir = config.base_dir / "data" / "projects"
        profiles_dir.mkdir(parents=True, exist_ok=True)
        return sorted(p.stem for p in profiles_dir.glob("*.json"))

    @staticmethod
    def delete(name: str) -> bool:
        path = config.base_dir / "data" / "projects" / f"{name}.json"
        if path.exists():
            path.unlink()
            return True
        return False


# ---------------------------------------------------------------------------
# Coleta de dados do projeto
# ---------------------------------------------------------------------------

_MANIFEST_FILES = [
    "package.json", "pyproject.toml", "requirements.txt", "Cargo.toml",
    "go.mod", "pom.xml", "build.gradle", "composer.json",
    "docker-compose.yml", "docker-compose.yaml", "Dockerfile",
    "tsconfig.json", "angular.json", "next.config.js", "next.config.ts",
    "vite.config.ts", "vite.config.js", "capacitor.config.ts",
    ".env.example", "README.md",
]

_IGNORE_DIRS = {
    "node_modules", ".venv", "venv", "__pycache__", ".git",
    "dist", "build", ".next", ".nuxt", "coverage", ".pytest_cache",
    ".angular", "android", "ios",
}

_ENTRY_POINT_NAMES = {
    "index.ts", "index.js", "main.ts", "main.py", "app.py", "server.py",
    "main.go", "main.rs", "App.tsx", "app.ts", "server.ts",
}


def collect_project_data(directory: Path) -> dict:
    """
    Coleta informações estruturais do projeto:
    manifests, árvore, entry points e arquivos-chave.
    """
    manifests: dict[str, str] = {}
    for name in _MANIFEST_FILES:
        fpath = directory / name
        if fpath.is_file():
            try:
                manifests[name] = fpath.read_text(encoding="utf-8", errors="replace")[:5_000]
            except Exception:
                pass

    structure = _build_tree(directory)
    entry_points, key_files = _find_key_files(directory)
    tech_stack = _detect_stack(manifests, directory)

    return {
        "manifests": manifests,
        "structure": structure,
        "entry_points": entry_points,
        "key_files": key_files,
        "tech_stack": tech_stack,
    }


def _build_tree(directory: Path, max_depth: int = 3) -> str:
    lines = [directory.name + "/"]

    def _walk(path: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda e: (e.is_file(), e.name))
        except PermissionError:
            return
        for i, entry in enumerate(entries):
            if entry.name in _IGNORE_DIRS or entry.name.startswith("."):
                continue
            connector = "└── " if i == len(entries) - 1 else "├── "
            lines.append(f"{prefix}{connector}{entry.name}{'/' if entry.is_dir() else ''}")
            if entry.is_dir():
                ext = "    " if i == len(entries) - 1 else "│   "
                _walk(entry, prefix + ext, depth + 1)

    _walk(directory, "", 1)
    return "\n".join(lines)


def _find_key_files(directory: Path) -> tuple[list[str], list[str]]:
    """Detecta entry points e arquivos de serviço/controller/route."""
    entry_points, key_files = [], []
    _KEY_PATTERNS = ("service", "controller", "router", "handler", "middleware",
                     "model", "schema", "repository", "store", "hook", "provider")

    for f in directory.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(directory)
        if any(part in _IGNORE_DIRS for part in rel.parts):
            continue
        if f.suffix.lower() not in {".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".rs"}:
            continue

        name_lower = f.name.lower()
        if name_lower in _ENTRY_POINT_NAMES:
            entry_points.append(str(rel))
        elif any(pat in name_lower for pat in _KEY_PATTERNS):
            key_files.append(str(rel))

    return entry_points[:10], key_files[:20]


def _detect_stack(manifests: dict[str, str], directory: Path) -> list[str]:
    """Infere o tech stack a partir dos manifests."""
    stack = []
    pkg = manifests.get("package.json", "")
    pyproject = manifests.get("pyproject.toml", "")

    # Frontend/Mobile
    if '"angular"' in pkg or '"@angular/core"' in pkg:
        stack.append("Angular")
    if '"react"' in pkg:
        stack.append("React")
    if '"@ionic/angular"' in pkg or '"@ionic/react"' in pkg:
        stack.append("Ionic")
    if '"next"' in pkg:
        stack.append("Next.js")
    if '"vue"' in pkg:
        stack.append("Vue.js")
    if '"@capacitor/core"' in pkg:
        stack.append("Capacitor")

    # Backend JS/TS
    if '"express"' in pkg:
        stack.append("Express")
    if '"fastify"' in pkg:
        stack.append("Fastify")
    if '"socket.io"' in pkg:
        stack.append("Socket.io")
    if '"typescript"' in pkg or (directory / "tsconfig.json").exists():
        stack.append("TypeScript")
    elif '"node"' in pkg or (directory / "package.json").exists():
        stack.append("Node.js")

    # Backend Python
    if "fastapi" in pyproject or "FastAPI" in manifests.get("requirements.txt", ""):
        stack.append("FastAPI")
    if "django" in pyproject or "Django" in manifests.get("requirements.txt", ""):
        stack.append("Django")
    if "flask" in pyproject:
        stack.append("Flask")

    # Banco de dados
    if '"pg"' in pkg or '"prisma"' in pkg or "postgresql" in pyproject.lower():
        stack.append("PostgreSQL")
    if '"mongoose"' in pkg or '"mongodb"' in pkg:
        stack.append("MongoDB")
    if '"ioredis"' in pkg or '"redis"' in pkg or "redis" in pyproject.lower():
        stack.append("Redis")

    # DevOps
    if (directory / "Dockerfile").exists():
        stack.append("Docker")
    if (directory / "docker-compose.yml").exists() or (directory / "docker-compose.yaml").exists():
        stack.append("Docker Compose")
    if (directory / ".github" / "workflows").exists():
        stack.append("GitHub Actions")

    return stack if stack else ["(stack não detectada)"]


# ---------------------------------------------------------------------------
# Geração do system prompt do projeto
# ---------------------------------------------------------------------------

def build_system_prompt(profile: ProjectProfile) -> str:
    """
    Monta o system prompt para o chat com contexto total do projeto.
    Este prompt é injetado em CADA requisição ao LLM enquanto o projeto estiver ativo.
    """
    stack_str = " · ".join(profile.tech_stack) if profile.tech_stack else "?"
    key_files_str = "\n".join(f"  - {f}" for f in profile.key_files[:10]) or "  (nenhum detectado)"
    entry_str = "\n".join(f"  - {f}" for f in profile.entry_points[:5]) or "  (nenhum detectado)"

    return f"""Você é um especialista no projeto **{profile.name}** e dará suporte completo sobre ele.

## Stack tecnológica
{stack_str}

## Entry points
{entry_str}

## Arquivos-chave
{key_files_str}

## Resumo do projeto
{profile.summary}

## Instruções
- Responda sempre em português de forma direta e objetiva
- Referencie arquivos específicos do projeto quando relevante (ex: `src/auth/auth.service.ts:42`)
- Quando sugerir código, use a linguagem e convenções detectadas no projeto
- Se o contexto RAG incluir trechos de código relevantes, use-os na resposta
- Priorize soluções que se integrem com a arquitetura existente do projeto
"""


# ---------------------------------------------------------------------------
# RAG-augmented retrieval para o chat
# ---------------------------------------------------------------------------

def retrieve_context(question: str, collection: str, top_k: int = 4) -> str:
    """
    Recupera chunks de código relevantes do projeto via RAG.
    Retorna string formatada para injetar no prompt do usuário.
    """
    try:
        from ia.rag.indexer import get_vectorstore
        vectorstore = get_vectorstore(collection)
        docs = vectorstore.similarity_search(question, k=top_k)
        if not docs:
            return ""

        parts = []
        for doc in docs:
            source = doc.metadata.get("relative_path", doc.metadata.get("source", "?"))
            parts.append(f"```\n# {source}\n{doc.page_content[:600]}\n```")

        return "\n\n".join(parts)
    except Exception:
        return ""
