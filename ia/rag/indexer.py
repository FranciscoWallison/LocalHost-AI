"""Indexação de projetos no ChromaDB para o sistema RAG."""

from __future__ import annotations

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from ia.config import config
from ia.core.output import console, print_info, print_success, print_error
from ia.rag.loaders import load_files, EXT_TO_LANG


# Mapa linguagem → Language enum do LangChain
_LANG_ENUM = {
    "python": Language.PYTHON,
    "ts": Language.TS,
    "js": Language.JS,
    "html": Language.HTML,
    "markdown": Language.MARKDOWN,
    "cpp": Language.CPP,
    "c": Language.C,
    "go": Language.GO,
    "java": Language.JAVA,
    "ruby": Language.RUBY,
    "rust": Language.RUST,
    "scala": Language.SCALA,
    "swift": Language.SWIFT,
}


def _get_splitter(language: str):
    """Retorna o text splitter adequado para a linguagem."""
    lang_enum = _LANG_ENUM.get(language)
    if lang_enum:
        return RecursiveCharacterTextSplitter.from_language(
            language=lang_enum,
            chunk_size=config.rag_chunk_size,
            chunk_overlap=config.rag_chunk_overlap,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=config.rag_chunk_size,
        chunk_overlap=config.rag_chunk_overlap,
    )


def _get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=config.model_embed,
        base_url=config.ollama_host,
    )


def index_directory(
    directory: Path,
    collection_name: str,
    reset: bool = False,
) -> int:
    """
    Indexa todos os arquivos suportados de um diretório no ChromaDB.
    Retorna o número de chunks indexados.
    """
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

    print_info(f"Carregando arquivos de '{directory}'...")
    docs = load_files(directory)

    if not docs:
        print_error("Nenhum arquivo encontrado para indexar.")
        return 0

    print_info(f"{len(docs)} arquivo(s) encontrado(s). Dividindo em chunks...")

    # Divide docs em chunks por linguagem
    all_chunks = []
    for doc in docs:
        lang = doc.metadata.get("language", "text")
        splitter = _get_splitter(lang)
        chunks = splitter.split_documents([doc])
        all_chunks.extend(chunks)

    print_info(f"{len(all_chunks)} chunk(s) gerado(s). Gerando embeddings...")

    embeddings = _get_embeddings()
    config.chroma_path.mkdir(parents=True, exist_ok=True)

    if reset:
        # Remove coleção existente
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(config.chroma_path))
            client.delete_collection(collection_name)
            print_info(f"Coleção '{collection_name}' removida para reindexação.")
        except Exception:
            pass

    # Indexa em lotes para mostrar progresso
    batch_size = 50
    vectorstore = None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Indexando...", total=len(all_chunks))

        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            if vectorstore is None:
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    collection_name=collection_name,
                    persist_directory=str(config.chroma_path),
                )
            else:
                vectorstore.add_documents(batch)
            progress.advance(task, len(batch))

    print_success(f"Indexados {len(all_chunks)} chunks na coleção '{collection_name}'.")
    return len(all_chunks)


def list_collections() -> list[str]:
    """Lista todas as coleções existentes no ChromaDB."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(config.chroma_path))
        return [c.name for c in client.list_collections()]
    except Exception:
        return []


def drop_collection(collection_name: str) -> bool:
    """Remove uma coleção do ChromaDB."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(config.chroma_path))
        client.delete_collection(collection_name)
        return True
    except Exception:
        return False


def get_vectorstore(collection_name: str) -> Chroma:
    """Retorna vectorstore de uma coleção existente."""
    embeddings = _get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.chroma_path),
    )
