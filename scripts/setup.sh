#!/usr/bin/env bash
# ============================================================
#  ia — Setup completo (Git Bash / WSL)
#  RTX 4070 Laptop | Python 3.13 | Windows 11
# ============================================================

set -euo pipefail

PROJECT_DIR="F:/projetos/Ia_local"
VENV_DIR="$PROJECT_DIR/.venv"
MODELS_DIR="$PROJECT_DIR/data/models"

CYAN='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

log()   { echo -e "${CYAN}→${NC} $*"; }
ok()    { echo -e "${GREEN}✓${NC} $*"; }
warn()  { echo -e "${YELLOW}!${NC} $*"; }
error() { echo -e "${RED}✗${NC} $*"; exit 1; }

echo ""
echo -e "${CYAN}============================================================${NC}"
echo -e "${CYAN}  ia — Setup da IA Local (Git Bash)${NC}"
echo -e "${CYAN}============================================================${NC}"
echo ""

# ----------------------------------------------------------
# Passo 1: Verificar Python
# ----------------------------------------------------------
log "[1/8] Verificando Python..."
python --version 2>&1 | grep -q "Python 3" || error "Python 3 não encontrado."
ok "$(python --version)"

# ----------------------------------------------------------
# Passo 2: Configurar variáveis de ambiente Ollama
# ----------------------------------------------------------
log "[2/8] Configurando variáveis de ambiente Ollama..."
mkdir -p "$MODELS_DIR"

# Adiciona ao ~/.bashrc se não existir
if ! grep -q "OLLAMA_MODELS" ~/.bashrc 2>/dev/null; then
    echo "export OLLAMA_MODELS=\"$MODELS_DIR\"" >> ~/.bashrc
    echo "export OLLAMA_HOST=\"127.0.0.1:11434\""  >> ~/.bashrc
fi
export OLLAMA_MODELS="$MODELS_DIR"
export OLLAMA_HOST="127.0.0.1:11434"
ok "OLLAMA_MODELS -> $MODELS_DIR"

# ----------------------------------------------------------
# Passo 3: Verificar/Instalar Ollama
# ----------------------------------------------------------
log "[3/8] Verificando Ollama..."
if command -v ollama &>/dev/null; then
    ok "Ollama já instalado: $(ollama --version)"
else
    warn "Ollama não encontrado. Baixando instalador Windows..."
    INSTALLER="$TEMP/OllamaSetup.exe"
    curl -fsSL "https://ollama.com/download/OllamaSetup.exe" -o "$INSTALLER"
    powershell.exe -Command "Start-Process '$INSTALLER' -ArgumentList '/SILENT' -Wait"
    ok "Ollama instalado."
fi

# ----------------------------------------------------------
# Passo 4: Criar ambiente virtual Python
# ----------------------------------------------------------
log "[4/8] Criando ambiente virtual Python..."
if [ -d "$VENV_DIR" ]; then
    ok ".venv já existe, mantendo."
else
    python -m venv "$VENV_DIR"
    ok ".venv criado em $VENV_DIR"
fi

# Ativa o venv
source "$VENV_DIR/Scripts/activate"

# ----------------------------------------------------------
# Passo 5: Instalar pacote Python
# ----------------------------------------------------------
log "[5/8] Instalando pacote ia-assistant..."
cd "$PROJECT_DIR"
pip install --upgrade pip -q
pip install -e . -q
ok "ia-assistant instalado."

# ----------------------------------------------------------
# Passo 6: Adicionar venv ao PATH
# ----------------------------------------------------------
log "[6/8] Adicionando venv ao PATH..."
VENV_SCRIPTS="$VENV_DIR/Scripts"
if ! grep -q "$VENV_SCRIPTS" ~/.bashrc 2>/dev/null; then
    echo "export PATH=\"$VENV_SCRIPTS:\$PATH\"" >> ~/.bashrc
fi
export PATH="$VENV_SCRIPTS:$PATH"
ok "PATH configurado."

# ----------------------------------------------------------
# Passo 7: Iniciar Ollama e baixar modelos
# ----------------------------------------------------------
log "[7/8] Iniciando Ollama e baixando modelos..."

# Verifica se Ollama está rodando
if ! curl -s http://127.0.0.1:11434/api/tags &>/dev/null; then
    log "Iniciando servidor Ollama..."
    powershell.exe -Command "Start-Process ollama -ArgumentList serve -WindowStyle Hidden"
    sleep 4
fi

log "Baixando nomic-embed-text:v1.5 (embeddings RAG)..."
ollama pull nomic-embed-text:v1.5

log "Baixando qwen2.5-coder:7b-instruct-q5_K_M (coding)..."
ollama pull qwen2.5-coder:7b-instruct-q5_K_M

log "Baixando llama3.1:8b-instruct-q5_K_M (geral)..."
ollama pull llama3.1:8b-instruct-q5_K_M

ok "Modelos baixados."

# ----------------------------------------------------------
# Passo 8: Criar .env e verificar
# ----------------------------------------------------------
log "[8/8] Finalizando..."
if [ ! -f "$PROJECT_DIR/.env" ]; then
    cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
    ok ".env criado."
else
    ok ".env já existe."
fi

echo ""
echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}  Setup concluído! Verificando instalação...${NC}"
echo -e "${GREEN}============================================================${NC}"
echo ""

ia models status || warn "Execute 'ia models status' após reabrir o terminal."

echo ""
echo -e "${CYAN}Próximos passos:${NC}"
echo "  ia chat                    # Chat interativo"
echo "  ia code review <arquivo>   # Revisar código"
echo "  ia sec scan <dir>          # Scan de segurança"
echo "  ia rag index <dir>         # Indexar projeto"
echo "  ia --help                  # Ver todos os comandos"
echo ""
