"""Comando: ia sec — análise de segurança OWASP Top 10."""

from __future__ import annotations

import re
from pathlib import Path

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.output import console, print_error, print_info, print_warning, make_findings_table
from ia.prompts.security import SECURITY_SCAN, SECURITY_AUDIT

app = typer.Typer(help="Análise de segurança (OWASP Top 10)")

_SUPPORTED_EXT = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs",
    ".php", ".rb", ".cs", ".sh", ".yaml", ".yml", ".env", ".json",
}

_IGNORE_DIRS = {
    "node_modules", ".venv", "venv", "__pycache__", ".git",
    "dist", "build", ".next", "coverage",
}


def _collect_files(directory: Path, depth: int = 3) -> list[Path]:
    """Coleta arquivos de código respeitando .gitignore básico e dirs ignorados."""
    import pathspec

    gitignore = directory / ".gitignore"
    spec = pathspec.PathSpec.from_lines(
        "gitignore",
        gitignore.read_text().splitlines() if gitignore.exists() else [],
    )

    results = []
    for f in directory.rglob("*"):
        if not f.is_file():
            continue
        # Verifica profundidade
        try:
            rel = f.relative_to(directory)
        except ValueError:
            continue
        if len(rel.parts) > depth + 1:
            continue
        # Ignora diretórios bloqueados
        if any(part in _IGNORE_DIRS for part in rel.parts):
            continue
        # Verifica extensão
        if f.suffix.lower() not in _SUPPORTED_EXT:
            continue
        # Respeita .gitignore
        if spec.match_file(str(rel)):
            continue
        results.append(f)
    return results


def _parse_findings(text: str, source_file: str = "") -> list[dict]:
    """Extrai findings estruturados do texto do LLM."""
    findings = []
    # Padrão: OWASP: A03 ... / Severidade: ALTO / Descrição: ...
    blocks = re.split(r"\n(?=OWASP:)", text, flags=re.IGNORECASE)
    for block in blocks:
        if not block.strip():
            continue
        owasp = re.search(r"OWASP:\s*(.+)", block, re.IGNORECASE)
        severity = re.search(r"Severidade:\s*(CRÍTICO|ALTO|MÉDIO|BAIXO|INFO|CRITICAL|HIGH|MEDIUM|LOW)",
                             block, re.IGNORECASE)
        desc = re.search(r"Descrição:\s*(.+?)(?=\nRemediação:|\nArquivo:|\nLinha:|$)",
                         block, re.IGNORECASE | re.DOTALL)
        if owasp or severity or desc:
            findings.append({
                "owasp": (owasp.group(1) if owasp else "—")[:20],
                "severity": (severity.group(1).upper() if severity else "INFO"),
                "file": source_file,
                "description": (desc.group(1).strip()[:120] if desc else block.strip()[:120]),
            })
    return findings


@app.command("scan")
def sec_scan(
    directory: Path = typer.Argument(..., help="Diretório para escanear"),
    owasp: str = typer.Option("TOP10", "--owasp", help="TOP10 ou ALL"),
    depth: int = typer.Option(3, "--depth", "-d", help="Profundidade máxima de subdiretórios"),
    output: Path = typer.Option(None, "--output", "-o", help="Exportar relatório em Markdown"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
) -> None:
    """Escaneia um diretório em busca de vulnerabilidades OWASP."""
    active_model = model or config.model_security

    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)
    if not directory.is_dir():
        print_error(f"'{directory}' não é um diretório válido.")
        raise typer.Exit(1)

    files = _collect_files(directory, depth)
    if not files:
        print_warning("Nenhum arquivo de código encontrado.")
        raise typer.Exit(0)

    console.print(f"\n[bold cyan]Scan de Segurança[/bold cyan] — {len(files)} arquivo(s)\n")

    all_findings: list[dict] = []
    report_parts: list[str] = [f"# Relatório de Segurança\n\nDiretório: `{directory}`\n\n"]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Analisando...", total=len(files))

        for f in files:
            progress.update(task, description=f"Analisando {f.name[:40]}...")
            try:
                content = f.read_text(encoding="utf-8", errors="replace")[:15_000]
            except Exception:
                progress.advance(task)
                continue

            lang = f.suffix.lstrip(".")
            prompt = (
                f"Analise este arquivo ({lang}) em busca de vulnerabilidades de segurança:\n\n"
                f"Arquivo: {f.name}\n```{lang}\n{content}\n```"
            )

            result = oc.chat_once(
                model=active_model,
                messages=[{"role": "user", "content": prompt}],
                system=SECURITY_SCAN,
            )

            findings = _parse_findings(result, f.name)
            all_findings.extend(findings)
            report_parts.append(f"## {f.name}\n\n{result}\n\n---\n\n")
            progress.advance(task)

    # Exibe tabela de resultados
    console.print()
    if all_findings:
        # Ordena por severidade
        sev_order = {"CRÍTICO": 0, "CRITICAL": 0, "ALTO": 1, "HIGH": 1,
                     "MÉDIO": 2, "MEDIUM": 2, "BAIXO": 3, "LOW": 3, "INFO": 4}
        all_findings.sort(key=lambda x: sev_order.get(x["severity"], 5))
        table = make_findings_table(all_findings)
        console.print(table)
        console.print(f"\n[dim]{len(all_findings)} finding(s) encontrado(s)[/dim]")
    else:
        print_info("Nenhum finding estruturado detectado. Verifique a saída bruta.")

    if output:
        output.write_text("".join(report_parts), encoding="utf-8")
        print_info(f"Relatório salvo em: {output}")


@app.command("audit")
def sec_audit(
    file: Path = typer.Argument(..., help="Arquivo para auditoria profunda"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar relatório em Markdown"),
) -> None:
    """Auditoria de segurança profunda de um único arquivo."""
    active_model = model or config.model_security

    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)
    if not file.is_file():
        print_error(f"'{file}' não encontrado.")
        raise typer.Exit(1)

    content = file.read_text(encoding="utf-8", errors="replace")[:30_000]
    lang = file.suffix.lstrip(".")
    prompt = (
        f"Realize uma auditoria de segurança profunda neste arquivo ({lang}):\n\n"
        f"```{lang}\n{content}\n```"
    )

    console.print(f"\n[bold cyan]Auditoria de Segurança: {file.name}[/bold cyan]\n")
    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=SECURITY_AUDIT,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Relatório salvo em: {output}")
