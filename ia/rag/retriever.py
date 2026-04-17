"""Pipeline RAG: retrieval + geração de resposta com contexto."""

from __future__ import annotations

from ia.config import config
from ia.rag.indexer import get_vectorstore


def query(
    question: str,
    collection_name: str,
    model: str | None = None,
    top_k: int | None = None,
) -> dict:
    """
    Realiza uma consulta RAG: recupera chunks relevantes e gera resposta.

    Returns:
        dict com 'answer' (str) e 'sources' (list[str])
    """
    from langchain_ollama import ChatOllama
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    active_model = model or config.model_general
    k = top_k or config.rag_top_k

    vectorstore = get_vectorstore(collection_name)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = ChatOllama(
        model=active_model,
        base_url=config.ollama_host,
        temperature=0.1,
    )

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Você é um assistente de desenvolvimento que responde perguntas sobre código "
            "usando o contexto fornecido.\n\n"
            "Contexto (trechos de código relevantes):\n{context}\n\n"
            "Pergunta: {question}\n\n"
            "Resposta em português, seja conciso e cite o arquivo fonte quando relevante:"
        ),
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt_template},
    )

    result = qa_chain.invoke({"query": question})

    sources = list(
        dict.fromkeys(
            doc.metadata.get("relative_path", doc.metadata.get("source", "?"))
            for doc in result.get("source_documents", [])
        )
    )

    return {
        "answer": result.get("result", ""),
        "sources": sources,
    }
