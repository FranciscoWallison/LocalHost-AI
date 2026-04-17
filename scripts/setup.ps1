# ============================================================
#  ia - Setup completo (PowerShell 5.1+)
#  RTX 4070 Laptop | Python 3.13 | Windows 11
# ============================================================
#  Execute como usuario normal (sem Administrador):
#    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
#    .\scripts\setup.ps1
# ============================================================
#
#  Estrutura criada em F:\projetos\Ia_local:
#    bin\          ollama.exe standalone (gitignore)
#    data\models\  modelos GGUF         (gitignore)
#    .venv\        ambiente Python      (gitignore)
# ============================================================

$ErrorActionPreference = "Stop"
$PROJECT_DIR = "F:\projetos\Ia_local"
$BIN_DIR     = "$PROJECT_DIR\bin"
$VENV_DIR    = "$PROJECT_DIR\.venv"
$MODELS_DIR  = "$PROJECT_DIR\data\models"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ia - Setup da IA Local" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ----------------------------------------------------------
# Passo 1: Verificar Python
# ----------------------------------------------------------
Write-Host "[1/8] Verificando Python..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO: Python nao encontrado. Instale Python 3.13+" -ForegroundColor Red
    exit 1
}
Write-Host "      OK: $pythonVersion" -ForegroundColor Green

# ----------------------------------------------------------
# Passo 2: Criar pastas do projeto
# ----------------------------------------------------------
Write-Host "[2/8] Criando estrutura de diretorios..." -ForegroundColor Yellow
$null = New-Item -ItemType Directory -Force -Path $BIN_DIR
$null = New-Item -ItemType Directory -Force -Path $MODELS_DIR
$null = New-Item -ItemType Directory -Force -Path "$PROJECT_DIR\data\sessions"
$null = New-Item -ItemType Directory -Force -Path "$PROJECT_DIR\data\projects"
Write-Host "      bin\, data\models\, data\sessions\, data\projects\ criados." -ForegroundColor Green

# ----------------------------------------------------------
# Passo 3: Configurar variaveis de ambiente para Ollama
# ----------------------------------------------------------
Write-Host "[3/8] Configurando variaveis de ambiente Ollama..." -ForegroundColor Yellow
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $MODELS_DIR, "User")
[Environment]::SetEnvironmentVariable("OLLAMA_HOST", "127.0.0.1:11434", "User")
$env:OLLAMA_MODELS = $MODELS_DIR
$env:OLLAMA_HOST   = "127.0.0.1:11434"
Write-Host "      OLLAMA_MODELS -> $MODELS_DIR" -ForegroundColor Green
Write-Host "      OLLAMA_HOST   -> 127.0.0.1:11434" -ForegroundColor Green

# ----------------------------------------------------------
# Passo 4: Instalar ollama.exe standalone em bin\
# ----------------------------------------------------------
Write-Host "[4/8] Instalando Ollama standalone em $BIN_DIR..." -ForegroundColor Yellow
$ollamaExe = "$BIN_DIR\ollama.exe"

if (Test-Path $ollamaExe) {
    Write-Host "      ollama.exe ja existe, mantendo." -ForegroundColor Green
} else {
    Write-Host "      Baixando ollama (zip, via curl)..." -ForegroundColor Cyan
    $ollamaZip = "$BIN_DIR\ollama.zip"
    $ollamaZipUrl = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"
    curl.exe -L -o $ollamaZip $ollamaZipUrl
    $zipSize = (Get-Item $ollamaZip -ErrorAction SilentlyContinue).Length
    if ($zipSize -lt 1000000) {
        Write-Host "ERRO: download incompleto ($zipSize bytes). Verifique conexao." -ForegroundColor Red
        exit 1
    }
    Write-Host "      Extraindo ollama.exe..." -ForegroundColor Cyan
    Expand-Archive -Path $ollamaZip -DestinationPath $BIN_DIR -Force
    Remove-Item $ollamaZip -ErrorAction SilentlyContinue
    if (-not (Test-Path $ollamaExe)) {
        Write-Host "ERRO: ollama.exe nao encontrado apos extracao." -ForegroundColor Red
        exit 1
    }
    Write-Host "      ollama.exe instalado em $BIN_DIR" -ForegroundColor Green
}

# Adicionar bin\ ao PATH do usuario (se ainda nao estiver)
$currentUserPath = [Environment]::GetEnvironmentVariable("PATH", "User")
if ($currentUserPath -eq $null) { $currentUserPath = "" }
if ($currentUserPath -notlike "*$BIN_DIR*") {
    $newUserPath = $BIN_DIR + ";" + $currentUserPath
    [Environment]::SetEnvironmentVariable("PATH", $newUserPath, "User")
    Write-Host "      $BIN_DIR adicionado ao PATH." -ForegroundColor Green
} else {
    Write-Host "      PATH ja contem $BIN_DIR." -ForegroundColor Green
}
# Disponibilizar na sessao atual
$env:PATH = $BIN_DIR + ";" + $env:PATH

# ----------------------------------------------------------
# Passo 5: Criar ambiente virtual Python
# ----------------------------------------------------------
Write-Host "[5/8] Criando ambiente virtual Python..." -ForegroundColor Yellow
if (Test-Path $VENV_DIR) {
    Write-Host "      .venv ja existe, mantendo..." -ForegroundColor Green
} else {
    python -m venv $VENV_DIR
    Write-Host "      .venv criado em $VENV_DIR" -ForegroundColor Green
}

# Ativa o venv para os passos seguintes
& "$VENV_DIR\Scripts\Activate.ps1"

# ----------------------------------------------------------
# Passo 6: Instalar pacote Python
# ----------------------------------------------------------
Write-Host "[6/8] Instalando pacote ia-assistant..." -ForegroundColor Yellow
Set-Location $PROJECT_DIR
python -m pip install --upgrade pip --quiet 2>$null
pip install -e . --quiet
Write-Host "      ia-assistant instalado." -ForegroundColor Green

# Adicionar .venv\Scripts ao PATH do usuario
$venvScripts = "$VENV_DIR\Scripts"
$currentUserPath = [Environment]::GetEnvironmentVariable("PATH", "User")
if ($currentUserPath -eq $null) { $currentUserPath = "" }
if ($currentUserPath -notlike "*$venvScripts*") {
    $newUserPath = $venvScripts + ";" + $currentUserPath
    [Environment]::SetEnvironmentVariable("PATH", $newUserPath, "User")
    $env:PATH = $venvScripts + ";" + $env:PATH
    Write-Host "      $venvScripts adicionado ao PATH." -ForegroundColor Green
} else {
    Write-Host "      PATH ja configurado." -ForegroundColor Green
}

# ----------------------------------------------------------
# Passo 7: Iniciar Ollama e baixar modelos essenciais
# ----------------------------------------------------------
Write-Host "[7/8] Iniciando Ollama e baixando modelos..." -ForegroundColor Yellow

# Inicia o servidor Ollama em background
$ollamaProc = Get-Process -Name "ollama" -ErrorAction SilentlyContinue
if ($ollamaProc) {
    Write-Host "      Ollama ja esta rodando." -ForegroundColor Green
} else {
    Write-Host "      Iniciando servidor Ollama..." -ForegroundColor Cyan
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 5
}

Write-Host "      Baixando modelos essenciais (pode demorar na 1a vez)..." -ForegroundColor Cyan
Write-Host "      1. nomic-embed-text:v1.5 (embeddings RAG, ~274 MB)..." -ForegroundColor Cyan
& $ollamaExe pull nomic-embed-text:v1.5

Write-Host "      2. qwen2.5-coder:7b-instruct-q5_K_M (coding, ~5.4 GB)..." -ForegroundColor Cyan
& $ollamaExe pull qwen2.5-coder:7b-instruct-q5_K_M

Write-Host "      3. llama3.1:8b-instruct-q5_K_M (geral, ~5.7 GB)..." -ForegroundColor Cyan
& $ollamaExe pull llama3.1:8b-instruct-q5_K_M

Write-Host "      Modelos baixados em $MODELS_DIR" -ForegroundColor Green

# ----------------------------------------------------------
# Passo 8: Criar .env e verificar instalacao
# ----------------------------------------------------------
Write-Host "[8/8] Finalizando configuracao..." -ForegroundColor Yellow

$envFile = "$PROJECT_DIR\.env"
if (-not (Test-Path $envFile)) {
    Copy-Item "$PROJECT_DIR\.env.example" $envFile
    Write-Host "      .env criado a partir de .env.example" -ForegroundColor Green
} else {
    Write-Host "      .env ja existe, mantendo." -ForegroundColor Green
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  Setup concluido!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Ollama:  $BIN_DIR\ollama.exe" -ForegroundColor White
Write-Host "  Modelos: $MODELS_DIR" -ForegroundColor White
Write-Host "  Python:  $VENV_DIR" -ForegroundColor White
Write-Host ""
Write-Host "  IMPORTANTE: Abra um novo terminal para o PATH ter efeito." -ForegroundColor Yellow
Write-Host ""

ia models status

Write-Host ""
Write-Host "Proximos passos:" -ForegroundColor Cyan
Write-Host "  ia chat                          # Chat interativo" -ForegroundColor White
Write-Host "  ia code review <arquivo>          # Revisar codigo" -ForegroundColor White
Write-Host "  ia project load <diretorio>       # Carregar projeto" -ForegroundColor White
Write-Host "  ia rag index <diretorio>          # Indexar projeto" -ForegroundColor White
Write-Host "  ia models pull                    # Baixar mais modelos" -ForegroundColor White
Write-Host "  ia --help                         # Ver todos os comandos" -ForegroundColor White
Write-Host ""
