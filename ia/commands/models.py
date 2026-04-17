"""Comandos: ia models list/pull/rm/recommend/status"""

import typer
from rich.table import Table
from rich import box

import ia.core.ollama_client as oc
from ia.core.output import console, print_success, print_error, print_info, print_warning, make_models_table

app = typer.Typer(help="Gerenciar modelos Ollama locais")

# Modelos recomendados para RTX 4070 Laptop 8GB
RECOMMENDED = [
    {
        "model": "qwen2.5-coder:7b-instruct-q5_K_M",
        "domain": "Coding (rápido)",
        "vram": "~5.4 GB GPU",
        "hybrid": False,
        "desc": "Melhor 7B para código — resposta rápida (~70 tok/s), uso diário",
    },
    {
        "model": "devstral-2",
        "domain": "Coding (agente)",
        "vram": "~7 GB GPU + RAM",
        "hybrid": True,
        "desc": "#1 open-source SWE-bench — multi-arquivo, refatoração complexa. Híbrido GPU+CPU",
    },
    {
        "model": "llama3.1:8b-instruct-q5_K_M",
        "domain": "Geral / Chat",
        "vram": "~5.7 GB GPU",
        "hybrid": False,
        "desc": "Uso geral, conversas, explicações",
    },
    {
        "model": "deepseek-r1:7b-qwen-distill-q5_K_M",
        "domain": "Segurança / Arch",
        "vram": "~5.4 GB GPU",
        "hybrid": False,
        "desc": "Chain-of-thought para análise de segurança e arquitetura",
    },
    {
        "model": "nomic-embed-text:v1.5",
        "domain": "Embeddings (RAG)",
        "vram": "~274 MB GPU",
        "hybrid": False,
        "desc": "Necessário para o sistema RAG de indexação de projetos",
    },
    {
        "model": "phi4-mini:3.8b-instruct-q8_0",
        "domain": "Rápido",
        "vram": "~4.1 GB GPU",
        "hybrid": False,
        "desc": "Respostas rápidas (ia chat --fast)",
    },
]

# Aviso sobre Devstral-2 e modo híbrido
DEVSTRAL_NOTE = (
    "[yellow]ℹ[/yellow]  [bold]Devstral-2[/bold] é 24B parâmetros (~14 GB Q4_K_M). "
    "Na RTX 4070 Laptop (8GB) roda em [bold]modo híbrido[/bold]: "
    "~17 camadas na GPU + resto na CPU/RAM.\n"
    "   Velocidade: ~6-9 tok/s (vs ~70 tok/s do qwen2.5-coder:7b na GPU).\n"
    "   [dim]Use para tarefas complexas de agente. Para chat diário, prefira qwen2.5-coder:7b.[/dim]"
)


@app.command("list")
def models_list() -> None:
    """Lista modelos instalados localmente."""
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)

    models = oc.list_local_models()
    if not models:
        print_warning("Nenhum modelo instalado. Use: ia models pull")
        return

    table = make_models_table(models)
    console.print(table)
    console.print(f"\n[dim]{len(models)} modelo(s) instalado(s)[/dim]")


@app.command("pull")
def models_pull(
    model: str = typer.Argument(None, help="Nome do modelo (ex: llama3.1:8b)"),
) -> None:
    """Baixa um modelo. Sem argumento, mostra menu interativo."""
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)

    if model:
        oc.pull_model(model)
        return

    # Menu interativo com os recomendados
    console.print("\n[header]Modelos recomendados para RTX 4070 Laptop (8GB VRAM):[/header]\n")
    for i, m in enumerate(RECOMMENDED, 1):
        local = "[success]✓[/success]" if oc.is_model_local(m["model"]) else "  "
        hybrid_tag = " [yellow][híbrido GPU+CPU][/yellow]" if m.get("hybrid") else ""
        console.print(
            f"  {local} [bold]{i}.[/bold] [model]{m['model']}[/model]{hybrid_tag}\n"
            f"       [dim]{m['domain']} · {m['vram']} · {m['desc']}[/dim]"
        )

    console.print(f"\n{DEVSTRAL_NOTE}\n")
    console.print("[dim]Digite o número ou o nome completo do modelo (Enter = todos exceto Devstral):[/dim]")
    choice = typer.prompt("Escolha", default="")

    if choice == "":
        # Baixa todos os não instalados — exclui Devstral-2 do pull automático
        # (usuário deve optar explicitamente pelo modelo híbrido)
        for m in RECOMMENDED:
            if m.get("hybrid"):
                print_info(f"Pulando {m['model']} (híbrido — baixe com: ia models pull devstral-2)")
                continue
            if not oc.is_model_local(m["model"]):
                oc.pull_model(m["model"])
            else:
                print_info(f"{m['model']} já instalado")
    elif choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(RECOMMENDED):
            oc.pull_model(RECOMMENDED[idx]["model"])
        else:
            print_error("Opção inválida")
    else:
        oc.pull_model(choice)


@app.command("rm")
def models_rm(
    model: str = typer.Argument(..., help="Nome do modelo a remover"),
) -> None:
    """Remove um modelo local."""
    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)

    if not oc.is_model_local(model):
        print_error(f"Modelo '{model}' não encontrado localmente.")
        raise typer.Exit(1)

    confirmed = typer.confirm(f"Remover '{model}'?", default=False)
    if not confirmed:
        print_info("Cancelado.")
        return

    import ollama
    client = ollama.Client(host="http://127.0.0.1:11434")
    try:
        client.delete(model)
        print_success(f"Modelo '{model}' removido.")
    except Exception as e:
        print_error(f"Falha ao remover: {e}")


@app.command("recommend")
def models_recommend() -> None:
    """Mostra modelos recomendados para seu hardware."""
    console.print("\n[header]Modelos recomendados — RTX 4070 Laptop (8 GB VRAM)[/header]\n")
    table = Table(box=box.ROUNDED, show_header=True, header_style="header")
    table.add_column("Domínio")
    table.add_column("Modelo", style="model")
    table.add_column("VRAM", justify="right")
    table.add_column("Instalado", justify="center")
    table.add_column("Descrição")

    table.add_column("Modo", justify="center")

    is_ollama_up = oc.is_available()
    for m in RECOMMENDED:
        if is_ollama_up:
            installed = "[success]Sim[/success]" if oc.is_model_local(m["model"]) else "[dim]Não[/dim]"
        else:
            installed = "[dim]?[/dim]"
        modo = "[yellow]Híbrido[/yellow]" if m.get("hybrid") else "[green]GPU[/green]"
        table.add_row(m["domain"], m["model"], m["vram"], installed, modo, m["desc"])

    console.print(table)
    console.print(f"\n{DEVSTRAL_NOTE}")
    console.print("\n[dim]Para baixar: ia models pull | Devstral-2: ia models pull devstral-2[/dim]")


@app.command("status")
def models_status() -> None:
    """Mostra status do servidor Ollama e uso de GPU."""
    console.print("\n[header]Status do servidor[/header]\n")

    if oc.is_available():
        print_success(f"Ollama rodando em {oc.config.ollama_host}")
    else:
        print_error("Ollama não está rodando")
        console.print("\n[dim]Para iniciar: ollama serve[/dim]")
        return

    gpu = oc.gpu_info()
    if gpu:
        console.print(
            f"\n[header]GPU[/header]\n"
            f"  Nome:        [model]{gpu['name']}[/model]\n"
            f"  VRAM total:  {gpu['total_gb']} GB\n"
            f"  VRAM livre:  [success]{gpu['free_gb']} GB[/success]\n"
            f"  VRAM em uso: {gpu['used_gb']} GB"
        )
    else:
        print_warning("Não foi possível obter info de GPU (nvidia-smi não encontrado)")

    models = oc.list_local_models()
    if models:
        console.print(f"\n[header]Modelos instalados ({len(models)})[/header]\n")
        table = make_models_table(models)
        console.print(table)
    else:
        print_warning("Nenhum modelo instalado. Use: ia models pull")
