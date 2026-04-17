"""Comando: ia chat — REPL interativo com contexto gerenciado e TurboQuant."""

from __future__ import annotations

import typer
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich import box

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.context import ContextManager
from ia.core.output import console, print_error, print_info, print_warning
from ia.core.session import Session
from ia.core.turboq import TurboProfile, describe_profile, profile_for_task

app = typer.Typer(help="Chat interativo com IA local")

_HELP_TEXT = """\
[dim]Comandos no chat:
  /exit              — sair
  /clear             — limpar histórico
  /history           — ver histórico
  /model <nome>      — trocar modelo
  /session <nome>    — ver sessões / salvar com nome
  /profile <nome>    — turbo|balanced|quality
  /ctx               — mostrar uso do contexto
  /cache clear       — limpar cache de queries
  /compress <código> — ver estatísticas de compressão
  /help              — esta ajuda[/dim]
"""


@app.callback(invoke_without_command=True)
def chat(
    ctx: typer.Context,
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    session_name: str = typer.Option(None, "--session", "-s", help="Nome da sessão persistente"),
    fast: bool = typer.Option(False, "--fast", "-f", help=f"Usa modelo rápido ({config.model_fast})"),
    system: str = typer.Option("", "--system", help="System prompt customizado"),
    profile: str = typer.Option("balanced", "--profile", "-p",
                                 help="Perfil TurboQuant: turbo|balanced|quality"),
    project_name: str = typer.Option(None, "--project", "-P",
                                      help="Projeto carregado (ia project load <dir>)"),
) -> None:
    """Inicia sessão de chat interativo com IA local (TurboQuant + ContextManager)."""
    if ctx.invoked_subcommand is not None:
        return

    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)

    # Modelo e perfil
    active_model = model or (config.model_fast if fast else config.model_general)
    try:
        active_profile = TurboProfile(profile.lower())
    except ValueError:
        print_warning(f"Perfil '{profile}' inválido. Usando 'balanced'.")
        active_profile = TurboProfile.BALANCED

    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    # Carrega perfil de projeto se informado
    _rag_collection = ""
    if project_name:
        from ia.core.project_context import ProjectProfile, retrieve_context as _retrieve_ctx
        try:
            _proj = ProjectProfile.load(project_name)
            default_system = _proj.system_prompt
            _rag_collection = _proj.rag_collection
        except FileNotFoundError as e:
            print_error(str(e))
            raise typer.Exit(1)
    else:
        _proj = None
        _retrieve_ctx = None  # type: ignore[assignment]

    session = Session(session_name)
    ctx_manager = ContextManager(model=active_model, system_prompt=system)

    # Descrição das opções TurboQuant ativas
    turbo_desc = describe_profile(active_model, active_profile)

    panel_content = (
        f"[bold cyan]ia chat[/bold cyan]\n"
        f"[dim]modelo: {active_model}[/dim]\n"
        f"[dim]sessão: {session.name}[/dim]\n"
        f"[dim]TurboQuant: {turbo_desc}[/dim]\n\n"
        + _HELP_TEXT
    )
    console.print(Panel(panel_content, border_style="cyan", expand=False))

    if _proj is not None:
        console.print(
            Panel(
                f"[bold green]Projeto:[/bold green] {_proj.name}\n"
                f"[dim]Stack: {' · '.join(_proj.tech_stack)}\n"
                f"RAG: {'ativo — chunks de código injetados automaticamente' if _rag_collection else 'sem índice (use ia project load sem --no-index)'}[/dim]",
                border_style="green",
                expand=False,
            )
        )

    if session.messages:
        stats = ctx_manager.stats(session.messages)
        console.print(
            f"[dim]Sessão '{session.name}' carregada — "
            f"{len(session.messages)} msgs | "
            f"~{stats['tokens_usados']:,} tokens ({stats['uso_pct']}% do ctx)[/dim]\n"
        )

    if not project_name:
        default_system = system or (
            "Você é um assistente de desenvolvimento de software sênior. "
            "Responda em português de forma concisa e direta. "
            "Use exemplos de código quando relevante."
        )

    while True:
        try:
            console.print("[bold cyan]Você:[/bold cyan] ", end="")
            user_input = input().strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Saindo...[/dim]")
            break

        if not user_input:
            continue

        # Comandos internos
        result = _handle_command(
            user_input, session, active_model, active_profile, ctx_manager
        )
        if result == "exit":
            break
        if result == "handled":
            continue

        # Compressão automática do input se muito longo
        if len(user_input) > 8_000:
            from ia.core.compressor import compress_prompt
            user_input = compress_prompt(user_input, max_chars=8_000)
            console.print("[dim]  [compressor] input comprimido automaticamente[/dim]")

        # Injeta contexto RAG do projeto (se ativo)
        send_input = user_input
        if _rag_collection and _retrieve_ctx is not None:
            rag_ctx = _retrieve_ctx(user_input, _rag_collection)
            if rag_ctx:
                send_input = f"{user_input}\n\n[Contexto do projeto]:\n{rag_ctx}"
                console.print("[dim]  [rag] contexto do projeto injetado[/dim]")

        session.add("user", send_input)

        console.print("\n[bold magenta]IA:[/bold magenta] ", end="")

        try:
            response = oc.chat_stream(
                model=active_model,
                messages=session.history_for_ollama(),
                system=default_system,
                profile=active_profile,
                use_context_manager=True,
            )
            session.add("assistant", response)
        except Exception as e:
            print_error(f"Erro: {e}")
            if session.messages and session.messages[-1]["role"] == "user":
                session.messages.pop()

        console.print()


def _handle_command(
    cmd: str,
    session: Session,
    active_model: str,
    active_profile: TurboProfile,
    ctx_manager: ContextManager,
) -> str:
    """
    Processa comandos internos do REPL.
    Retorna "exit" | "handled" | "" (não é comando).
    """
    if not cmd.startswith("/"):
        return ""

    parts = cmd.split(maxsplit=2)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    arg2 = parts[2].strip() if len(parts) > 2 else ""

    if command == "/exit":
        console.print("[dim]Sessão encerrada.[/dim]")
        return "exit"

    elif command == "/clear":
        session.clear()
        print_info("Histórico limpo.")

    elif command == "/history":
        if not session.messages:
            print_warning("Histórico vazio.")
        else:
            console.print(Rule("[dim]Histórico[/dim]"))
            for msg in session.messages:
                role_style = "cyan" if msg["role"] == "user" else "magenta"
                role_label = "Você" if msg["role"] == "user" else "IA"
                console.print(f"[{role_style}]{role_label}:[/{role_style}] {msg['content'][:200]}")
            console.print(Rule())

    elif command == "/model":
        if arg:
            print_info(f"Para trocar de modelo inicie: ia chat --model {arg}")
        else:
            print_info(f"Modelo atual: {active_model}")

    elif command == "/profile":
        if arg:
            try:
                p = TurboProfile(arg.lower())
                desc = describe_profile(active_model, p)
                print_info(f"Para mudar perfil inicie: ia chat --profile {arg}\n  {desc}")
            except ValueError:
                print_warning(f"Perfil '{arg}' inválido. Opções: turbo | balanced | quality")
        else:
            desc = describe_profile(active_model, active_profile)
            print_info(f"Perfil atual: {desc}")

    elif command == "/ctx":
        stats = ctx_manager.stats(session.history_for_ollama())
        table = Table(box=box.SIMPLE, show_header=False)
        table.add_column(style="dim", width=20)
        table.add_column()
        table.add_row("Modelo", stats["modelo"])
        table.add_row("Tokens usados", f"~{stats['tokens_usados']:,}")
        table.add_row("Limite seguro", f"{stats['limite_seguro']:,}")
        table.add_row("Limite total", f"{stats['limite_total']:,}")
        uso = stats["uso_pct"]
        cor = "green" if uso < 60 else "yellow" if uso < 85 else "red"
        table.add_row("Uso", f"[{cor}]{uso}%[/{cor}]")
        console.print(table)

    elif command == "/cache":
        if arg == "clear":
            from ia.core.compressor import query_cache
            n = query_cache.clear()
            print_info(f"Cache limpo: {n} entrada(s) removida(s).")
        else:
            from ia.core.compressor import query_cache
            s = query_cache.stats()
            print_info(f"Cache: {s['entradas']} entrada(s) | {s['tamanho_kb']} KB")

    elif command == "/compress":
        if arg:
            from ia.core.compressor import compress_code, estimate_tokens
            _, stats = compress_code(arg + (" " + arg2 if arg2 else ""), strip_blank_lines=True)
            tokens_before = estimate_tokens(arg)
            print_info(
                f"Original: {stats['original_chars']} chars / ~{tokens_before} tokens | "
                f"Comprimido: {stats['compressed_chars']} chars | "
                f"Redução: {stats['reduction_pct']}%"
            )
        else:
            print_warning("Uso: /compress <código>")

    elif command == "/session":
        if arg:
            print_info(f"Sessão salva como '{session.name}'. Carregue com: ia chat --session {arg}")
        else:
            sessions = Session.list_sessions()
            if sessions:
                console.print("[dim]Sessões:[/dim]")
                for s in sessions[:10]:
                    console.print(f"  [dim]·[/dim] {s}")
            else:
                print_warning("Nenhuma sessão salva.")

    elif command == "/help":
        console.print(_HELP_TEXT)

    else:
        print_warning(f"Comando desconhecido: {command}. Digite /help.")

    return "handled"
