"""Comando: ia devops — Dockerfile, Docker Compose, CI/CD."""

from __future__ import annotations

from pathlib import Path

import typer

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.output import console, print_error, print_info, print_code
from ia.prompts.devops import DOCKERFILE_GENERATE, DOCKERFILE_OPTIMIZE, CI_GENERATE, COMPOSE_GENERATE

app = typer.Typer(help="DevOps: Dockerfile, CI/CD, Docker Compose")


@app.command("dockerfile")
def devops_dockerfile(
    lang: str = typer.Option("node", "--lang", "-l",
                              help="Linguagem: python|node|java|go|rust"),
    base: str = typer.Option("slim", "--base", "-b",
                              help="Imagem base: slim|alpine|distroless"),
    port: int = typer.Option(3000, "--port", "-p", help="Porta exposta pela aplicação"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar em arquivo"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    dir: Path = typer.Option(Path("."), "--dir", "-d",
                              help="Diretório do projeto (para ler package.json etc.)"),
) -> None:
    """Gera um Dockerfile de produção otimizado."""
    active_model = model or config.model_devops

    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    # Tenta ler arquivos de contexto do projeto
    context_files = {}
    context_names = {
        "node": ["package.json", "package-lock.json", ".nvmrc", ".node-version"],
        "python": ["pyproject.toml", "requirements.txt", "Pipfile"],
        "java": ["pom.xml", "build.gradle"],
        "go": ["go.mod", "go.sum"],
        "rust": ["Cargo.toml"],
    }
    for fname in context_names.get(lang, []):
        fpath = dir / fname
        if fpath.exists():
            context_files[fname] = fpath.read_text(encoding="utf-8", errors="replace")[:3_000]

    context_section = "\n\n".join(
        f"```\n# {k}\n{v}\n```" for k, v in context_files.items()
    )

    prompt = (
        f"Gere um Dockerfile de produção para uma aplicação {lang.upper()} com:\n"
        f"- Imagem base: {base}\n"
        f"- Porta: {port}\n"
        f"- Build multi-stage\n\n"
        + (f"Contexto do projeto:\n{context_section}" if context_section else "")
    )

    console.print(f"\n[bold cyan]Gerando Dockerfile ({lang}/{base})[/bold cyan]\n")
    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=DOCKERFILE_GENERATE,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Dockerfile salvo em: {output}")


@app.command("optimize")
def devops_optimize(
    dockerfile: Path = typer.Argument(..., help="Caminho para o Dockerfile"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar Dockerfile otimizado"),
) -> None:
    """Analisa e otimiza um Dockerfile existente."""
    active_model = model or config.model_devops

    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)
    if not dockerfile.is_file():
        print_error(f"'{dockerfile}' não encontrado.")
        raise typer.Exit(1)

    content = dockerfile.read_text(encoding="utf-8")
    print_code(content, "dockerfile", title=str(dockerfile))

    prompt = f"Otimize este Dockerfile:\n\n```dockerfile\n{content}\n```"

    console.print(f"\n[bold cyan]Otimizando Dockerfile[/bold cyan]\n")
    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=DOCKERFILE_OPTIMIZE,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Dockerfile otimizado salvo em: {output}")


@app.command("ci")
def devops_ci(
    platform: str = typer.Option("github", "--platform", "-p",
                                  help="Plataforma: github|gitlab|bitbucket"),
    lang: str = typer.Option("node", "--lang", "-l",
                              help="Linguagem principal: node|python|java|go"),
    deploy_target: str = typer.Option("", "--deploy", "-d",
                                       help="Destino de deploy: vercel|docker|k8s|aws"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar pipeline em arquivo"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    dir: Path = typer.Option(Path("."), "--dir", help="Diretório do projeto"),
) -> None:
    """Gera pipeline de CI/CD para o projeto."""
    active_model = model or config.model_devops

    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    deploy_note = f"com deploy para {deploy_target}" if deploy_target else ""
    prompt = (
        f"Gere um pipeline CI/CD completo para {platform.title()} Actions/CI.\n"
        f"Stack: {lang.upper()} {deploy_note}\n"
        f"Inclua: lint, testes, build, e deploy (se aplicável)."
    )

    console.print(f"\n[bold cyan]Gerando pipeline {platform.title()} CI[/bold cyan]\n")
    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=CI_GENERATE,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Pipeline salvo em: {output}")


@app.command("compose")
def devops_compose(
    services: str = typer.Option("", "--services", "-s",
                                  help="Serviços separados por vírgula (ex: api,postgres,redis)"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar docker-compose.yml"),
    dir: Path = typer.Option(Path("."), "--dir", help="Diretório do projeto"),
) -> None:
    """Gera docker-compose.yml para o projeto."""
    active_model = model or config.model_devops

    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    service_list = [s.strip() for s in services.split(",") if s.strip()] if services else []
    service_desc = f"Serviços necessários: {', '.join(service_list)}" if service_list else ""

    prompt = (
        f"Gere um docker-compose.yml completo para um ambiente de desenvolvimento/produção.\n"
        f"{service_desc}\n"
        f"Inclua healthchecks, volumes nomeados e variáveis via .env."
    )

    console.print(f"\n[bold cyan]Gerando docker-compose.yml[/bold cyan]\n")
    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=COMPOSE_GENERATE,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"docker-compose.yml salvo em: {output}")
