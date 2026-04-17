# ia — IA Local para Desenvolvimento

> Assistente de IA rodando **inteiramente no seu SSD**, sem internet, sem custos de API.  
> Ollama + CUDA (RTX 4070 Laptop) · TurboQuant · RAG · OWASP · DevOps

---

## Sumário

- [Como funciona](#como-funciona)
- [Pré-requisitos](#pré-requisitos)
- [Setup](#setup)
- [Modelos e TurboQuant](#modelos-e-turboq)
- [Comandos](#comandos)
  - [chat](#chat)
  - [code](#code)
  - [sec](#sec)
  - [arch](#arch)
  - [devops](#devops)
  - [rag](#rag)
  - [models](#models)
- [Exemplos com projetos reais](#exemplos-com-projetos-reais)
  - [FinTrack — API Fintech (TypeScript/Node)](#fintrack)
  - [MediConnect — App Saúde (Angular/Ionic + Python)](#mediconnect)
  - [ShieldAuth — Microsserviço de Auth (FastAPI)](#shieldauth)
  - [LogiFleet — Gestão de Frota (React + Node)](#logifleet)
- [Configuração avançada](#configuração-avançada)
- [Arquitetura interna](#arquitetura-interna)
- [Estrutura de arquivos](#estrutura-de-arquivos)
- [Desenvolvimento e testes](#desenvolvimento-e-testes)

---

## Como funciona

```
┌─────────────────────────────────────────────────────────────────┐
│  CLI `ia`  (Python + Typer)                                     │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │  ia chat │  │ ia code  │  │  ia sec  │  │  ia devops/rag │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───────┬────────┘  │
│       │              │              │                │           │
│  ┌────▼──────────────▼──────────────▼────────────────▼───────┐  │
│  │  ContextManager · TurboQuant · Compressor · QueryCache    │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                                │                                 │
│  ┌─────────────────────────────▼──────────────────────────────┐ │
│  │  Ollama  (CUDA · RTX 4070 · GGUF quantizados)              │ │
│  │  ├── qwen2.5-coder:7b   (coding rápido — 100% GPU)         │ │
│  │  ├── devstral-2         (coding agente — GPU+CPU híbrido)  │ │
│  │  ├── llama3.1:8b        (geral / chat)                     │ │
│  │  ├── deepseek-r1:7b     (segurança / arquitetura)          │ │
│  │  ├── phi4-mini:3.8b     (respostas rápidas)                │ │
│  │  └── nomic-embed-text   (embeddings para RAG)              │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  ChromaDB  (banco vetorial local · RAG de projetos)        │ │
│  └────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

**Três camadas de performance automáticas:**

| Camada | Arquivo | O que faz |
|--------|---------|-----------|
| **TurboQuant** | `ia/core/turboq.py` | Configura `num_gpu`, `num_ctx`, `temperature` ideais por modelo/perfil |
| **ContextManager** | `ia/core/context.py` | Monitora tokens; comprime/sumariza contexto antes de estourar a janela |
| **Compressor** | `ia/core/compressor.py` | Remove redundâncias de código; extrai só a função relevante; cache de queries |

---

## Pré-requisitos

| Requisito | Mínimo | Testado |
|-----------|--------|---------|
| OS | Windows 10 | Windows 11 Pro |
| Python | 3.11+ | 3.13.7 |
| GPU | NVIDIA 6 GB VRAM | RTX 4070 Laptop 8 GB |
| Driver NVIDIA | 520+ | 581.95 |
| CUDA | 11.8+ | 12.0 |
| RAM | 16 GB | 32 GB recomendado para Devstral-2 híbrido |
| Espaço em disco | 20 GB | 40+ GB (com todos os modelos) |

> **Sem GPU?** O Ollama roda em CPU puro, mas é ~10-20x mais lento.  
> Altere `num_gpu=0` no `.env` e use apenas modelos ≤ 7B.

---

## Setup

### Opção 1 — PowerShell (recomendado)

```powershell
# Permitir scripts locais (só precisa fazer uma vez)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

cd F:\projetos\Ia_local
.\scripts\setup.ps1
```

### Opção 2 — Git Bash

```bash
cd /f/projetos/Ia_local
bash scripts/setup.sh
```

**O que o setup faz automaticamente:**

1. Define `OLLAMA_MODELS=F:\projetos\Ia_local\data\models` (modelos ficam no SSD, não no C:)
2. Baixa e instala o Ollama silenciosamente
3. Cria `.venv` Python isolado em `F:\projetos\Ia_local\.venv`
4. Instala o pacote: `pip install -e .` → registra o comando `ia` no PATH
5. Puxa os modelos essenciais: `nomic-embed-text`, `qwen2.5-coder:7b`, `llama3.1:8b`
6. Cria o `.env` a partir do `.env.example`
7. Verifica a instalação com `ia models status`

```
✓ Ollama rodando em http://127.0.0.1:11434
  GPU     NVIDIA GeForce RTX 4070 Laptop GPU (7.2 GB livre / 8.0 GB total)
  Modelos qwen2.5-coder:7b-instruct-q5_K_M   5.4 GB
          llama3.1:8b-instruct-q5_K_M         5.7 GB
          nomic-embed-text:v1.5              274 MB
```

---

## Modelos e TurboQuant

### Tabela de modelos

| Domínio | Modelo | Quant | VRAM | Modo | Velocidade |
|---------|--------|-------|------|------|-----------|
| Coding (diário) | `qwen2.5-coder:7b-instruct-q5_K_M` | Q5_K_M | ~5.4 GB | GPU total | ~70 tok/s |
| Coding (agente) | `devstral-2` | Q4_K_M | ~7 GB GPU + RAM | **Híbrido** | ~6-9 tok/s |
| Geral / Chat | `llama3.1:8b-instruct-q5_K_M` | Q5_K_M | ~5.7 GB | GPU total | ~55 tok/s |
| Segurança / Arch | `deepseek-r1:7b-qwen-distill-q5_K_M` | Q5_K_M | ~5.4 GB | GPU total | ~60 tok/s |
| Embeddings (RAG) | `nomic-embed-text:v1.5` | F16 | ~274 MB | GPU total | — |
| Rápido | `phi4-mini:3.8b-instruct-q8_0` | Q8_0 | ~4.1 GB | GPU total | ~120 tok/s |

### Perfis TurboQuant

O TurboQuant configura automaticamente os parâmetros Ollama para cada modelo e perfil.  
Todos os comandos aceitam `--profile turbo|balanced|quality`.

```
┌─────────────────────────────────────────────────────────────────────┐
│  Perfis TurboQuant para RTX 4070 Laptop (8 GB VRAM)                │
├──────────────┬──────────┬────────────┬─────────────┬───────────────┤
│  Perfil      │ num_ctx  │ VRAM aprox │ Temperatura │ Uso ideal     │
├──────────────┼──────────┼────────────┼─────────────┼───────────────┤
│  turbo       │  4.096   │ ~6.0 GB    │ 0.05        │ Chat rápido   │
│  balanced    │  8.192   │ ~6.5 GB    │ 0.10        │ Uso diário    │
│  quality     │ 16.384   │ ~7.4 GB    │ 0.15        │ Análise deep  │
└──────────────┴──────────┴────────────┴─────────────┴───────────────┘

  Devstral-2 (híbrido — número de camadas na GPU):
├──────────────┬──────────┬────────────┬─────────────────────────────┤
│  turbo       │  4.096   │ 14 camadas │ ~5.8 GB VRAM + CPU          │
│  balanced    │  8.192   │ 17 camadas │ ~7.0 GB VRAM + CPU          │
│  quality     │ 16.384   │ 20 camadas │ ~8.0 GB VRAM + CPU          │
└──────────────┴──────────┴────────────┴─────────────────────────────┘
```

### Devstral-2 — Modelo de Agente de Código

Devstral-2 (Mistral x All Hands AI) é o **melhor modelo open-source para engenharia de software**  
(#1 SWE-bench open-source). É 24B parâmetros e roda em modo híbrido na sua GPU.

```bash
# Baixar Devstral-2 (~14 GB — pode demorar na primeira vez)
ia models pull devstral-2

# Usar no chat com perfil balanced (recomendado para Devstral-2)
ia chat --model devstral-2 --profile balanced

# Revisão com Devstral-2 (flag --agent)
ia code review src/payments/ --agent

# Para tarefas simples, qwen2.5-coder é mais rápido:
ia code review src/utils.ts           # ~70 tok/s (GPU total)
ia code review src/payments/ --agent  # ~7 tok/s  (híbrido, qualidade superior)
```

**Quando usar qual:**

| Tarefa | Modelo recomendado |
|--------|-------------------|
| Snippets, explicações rápidas | `qwen2.5-coder:7b` (padrão) |
| Refatoração de módulo inteiro | `devstral-2 --agent` |
| Análise de segurança crítica | `devstral-2 --agent` |
| Multi-arquivo, impacto cruzado | `devstral-2 --agent` |
| Chat geral, perguntas | `llama3.1:8b` |
| RAG de código | `llama3.1:8b` |

---

## Comandos

### chat

```bash
ia chat                                         # Chat geral (llama3.1:8b)
ia chat --fast                                  # Rápido (phi4-mini, ~120 tok/s)
ia chat --model devstral-2 --profile balanced   # Devstral-2 modo agente
ia chat --session nome-da-sessao               # Sessão nomeada e persistente
ia chat --system "Você é um especialista em Kubernetes"  # System prompt customizado
ia chat --profile quality                       # Janela de contexto maior (16k tokens)
```

**Comandos internos do REPL:**

| Comando | Ação |
|---------|------|
| `/exit` | Encerra a sessão |
| `/clear` | Limpa o histórico |
| `/history` | Exibe mensagens da sessão |
| `/ctx` | Mostra uso da janela de contexto (%) |
| `/profile quality` | Troca o perfil TurboQuant |
| `/cache clear` | Limpa o cache de queries em disco |
| `/compress <código>` | Mostra % de redução para um trecho |
| `/session` | Lista sessões salvas |
| `/help` | Lista todos os comandos |

---

### code

```bash
# Revisão de código
ia code review <arquivo>
ia code review <diretório>           # Revisa até 10 arquivos
ia code review <arquivo> --focus security   # Foco em vulnerabilidades
ia code review <arquivo> --focus perf       # Foco em performance
ia code review <arquivo> --focus style      # Foco em legibilidade
ia code review <arquivo> --agent            # Usa Devstral-2 (tarefas complexas)

# Explicação
ia code explain <arquivo>

# Refatoração
ia code refactor <arquivo>
ia code refactor <arquivo> --output refatorado.ts
ia code refactor <arquivo> --agent          # Refatoração profunda com Devstral-2

# Geração de testes
ia code test <arquivo>
ia code test <arquivo> --output tests/unit/arquivo.test.ts
```

---

### sec

```bash
# Scan de segurança OWASP Top 10
ia sec scan <diretório>
ia sec scan <diretório> --depth 4           # Profundidade de subdiretórios
ia sec scan <diretório> --output report.md  # Exporta relatório Markdown
ia sec scan <diretório> --owasp ALL         # Inclui categorias INFO

# Auditoria profunda de arquivo único
ia sec audit <arquivo>
ia sec audit <arquivo> --output auditoria.md
```

---

### arch

```bash
ia arch analyze                              # Analisa o diretório atual
ia arch analyze --dir <diretório>
ia arch analyze --output arquitetura.md
```

---

### devops

```bash
# Gerar Dockerfile
ia devops dockerfile --lang node --base slim
ia devops dockerfile --lang python --port 8000 --base slim
ia devops dockerfile --lang go --base distroless
ia devops dockerfile --lang node --output Dockerfile.prod

# Otimizar Dockerfile existente
ia devops optimize Dockerfile
ia devops optimize Dockerfile --output Dockerfile.otimizado

# Pipeline CI/CD
ia devops ci --platform github --lang node
ia devops ci --platform github --lang python --deploy docker
ia devops ci --output .github/workflows/ci.yml

# Docker Compose
ia devops compose --services api,postgres,redis
ia devops compose --services backend,frontend,mongo,nginx --output docker-compose.yml
```

---

### rag

```bash
# Indexar projeto
ia rag index <diretório>
ia rag index <diretório> --name nome-da-colecao
ia rag index <diretório> --name projeto-v2 --reset  # Reindexar do zero

# Consultar
ia rag query "sua pergunta"
ia rag query "sua pergunta" --collection nome-da-colecao
ia rag query "sua pergunta" --top-k 10    # Mais chunks de contexto

# Gerenciar coleções
ia rag list
ia rag drop nome-da-colecao
```

---

### models

```bash
ia models status                      # Ollama + info GPU + modelos instalados
ia models list                        # Lista modelos locais com tamanho
ia models recommend                   # Tabela de recomendados para o hardware
ia models pull                        # Menu interativo
ia models pull devstral-2             # Baixar modelo específico
ia models rm phi4-mini:3.8b-instruct-q8_0   # Remover modelo
```

---

## Exemplos com projetos reais

---

### FinTrack

**Projeto:** API REST de rastreamento de investimentos  
**Stack:** Node.js · TypeScript · Express · PostgreSQL · JWT  
**Situação:** Equipe detectou lentidão no endpoint de portfólio e suspeita de vulnerabilidade no auth.

#### 1. Revisar módulo de autenticação antes do deploy

```bash
ia code review src/auth/ --focus security
```

```
Revisão: auth.service.ts
─────────────────────────────────────────────────────
[ALTO] Hardcoded JWT secret em jwt.config.ts linha ~12
  → process.env.JWT_SECRET não validado na inicialização.
    Se ausente, usa string vazia como secret.
  Remediação: throw new Error('JWT_SECRET obrigatório') no bootstrap.

[ALTO] Token sem rotação em refresh.service.ts linha ~34
  → Refresh tokens não são invalidados após uso (replay attack possível).
  Remediação: armazenar hash do último token válido no Redis/DB.

[MÉDIO] Ausência de rate limiting em auth.controller.ts
  → Endpoint POST /auth/login sem limite de tentativas.
  Remediação: usar express-rate-limit com limite de 5/min por IP.
```

#### 2. Scan OWASP completo do backend antes do release

```bash
ia sec scan src/ --output relatorios/seguranca-v1.2.md
```

```
Escaneando 43 arquivos...
████████████████████████ 100%

┌─────────────┬────────┬──────────────────────┬──────────────────────────────┐
│ Severidade  │ OWASP  │ Arquivo              │ Descrição                    │
├─────────────┼────────┼──────────────────────┼──────────────────────────────┤
│ ALTO        │ A03    │ portfolio.service.ts  │ Query parametrizada ausente  │
│ ALTO        │ A02    │ jwt.config.ts        │ Secret hardcoded             │
│ MÉDIO       │ A07    │ refresh.service.ts   │ Refresh token sem invalidação│
│ MÉDIO       │ A04    │ auth.controller.ts   │ Sem rate limiting            │
│ BAIXO       │ A09    │ logger.ts            │ PII (email) nos logs         │
└─────────────┴────────┴──────────────────────┴──────────────────────────────┘

5 finding(s) | Relatório salvo em relatorios/seguranca-v1.2.md
```

#### 3. Gerar testes para o serviço de portfólio

```bash
ia code test src/portfolio/portfolio.service.ts --output tests/unit/portfolio.service.test.ts
```

#### 4. Analisar arquitetura do projeto

```bash
ia arch analyze --dir . --output docs/arquitetura.md
```

```
## Resumo Executivo
• API Express monolítica com 3 domínios bem definidos (auth, portfolio, transactions)
• PostgreSQL com Prisma ORM — bom para consistência transacional
• Ausência de camada de cache: endpoint GET /portfolio faz N queries a cada chamada
• JWT stateless sem blacklist — impossibilita revogação imediata

## Riscos Prioritários
1. [G] Cache: GET /portfolio sem Redis → latência O(n_assets) por requisição
2. [M] Sem health check no Dockerfile
3. [P] Migrations sem rollback documentado

## Recomendações
• Adicionar Redis para cache de portfólio (TTL 30s) — esforço M
• Implementar refresh token rotation — esforço P
• Multi-stage Dockerfile para reduzir imagem de 1.2GB → ~180MB — esforço P
```

#### 5. Gerar Dockerfile de produção

```bash
ia devops dockerfile --lang node --base slim --port 3000 --output Dockerfile
```

#### 6. Indexar o projeto para consultas rápidas

```bash
ia rag index src/ --name fintrack-api

# Consultas durante o desenvolvimento
ia rag query "como funciona o cálculo de rentabilidade" --collection fintrack-api
ia rag query "quais endpoints fazem query no banco" --collection fintrack-api
ia rag query "onde está o middleware de autenticação" --collection fintrack-api
```

---

### MediConnect

**Projeto:** App mobile de gestão de consultas médicas  
**Stack:** Angular 20 · Ionic 8 · Capacitor · Python FastAPI (backend)  
**Situação:** Novo desenvolvedor entrando no time; backend com dívida técnica pesada.

#### 1. Entender o serviço de agendamento antes de mexer

```bash
ia code explain backend/services/scheduling_service.py
```

```
## O que faz
Gerencia a lógica de agendamento de consultas médicas com suporte a
múltiplos fusos horários e bloqueio de agenda por médico.

## Fluxo principal
1. validate_slot() — verifica disponibilidade no DB via Redis lock (TTL 30s)
2. create_appointment() — cria no PostgreSQL dentro de transação
3. notify_parties() — emite evento no RabbitMQ (notificação assíncrona)

## Não-óbvio
• O lock Redis usa chave "{doctor_id}:{slot_timestamp}" — colisão possível
  se dois pacientes reservam slots de médicos diferentes no mesmo segundo.
• O método cancel_appointment() NÃO libera o Redis lock — bug latente.
```

#### 2. Refatorar o módulo de notificação com Devstral-2

```bash
ia code refactor backend/notifications/notifier.py --agent --output backend/notifications/notifier_v2.py
```

```
! Modo agente: usando devstral-2 (híbrido GPU+CPU, ~7 tok/s).

Refatoração: notifier.py
──────────────────────────────────────────────────────
# ANTES: classe monolítica com 380 linhas
class Notifier:
    def notify(self, event_type, user_id, data):
        if event_type == 'appointment_created':
            self._send_email(...)
            self._send_sms(...)
            self._send_push(...)
        elif event_type == 'appointment_cancelled':
            ...  # 200 linhas mais

# DEPOIS: strategy pattern + async
class NotificationStrategy(Protocol):
    async def send(self, user: User, payload: dict) -> None: ...

class EmailStrategy(NotificationStrategy): ...
class SMSStrategy(NotificationStrategy): ...
class PushStrategy(NotificationStrategy): ...

class Notifier:
    def __init__(self, strategies: list[NotificationStrategy]):
        self._strategies = strategies

    async def notify(self, event: NotificationEvent) -> None:
        await asyncio.gather(*[s.send(event.user, event.payload)
                                for s in self._strategies])
```

#### 3. Gerar pipeline CI/CD para o monorepo (Angular + FastAPI)

```bash
# Pipeline para o backend Python
ia devops ci --platform github --lang python --deploy docker \
             --output .github/workflows/backend-ci.yml

# Docker Compose para desenvolvimento local
ia devops compose \
  --services api,postgres,redis,rabbitmq \
  --output docker-compose.dev.yml
```

#### 4. Sessão de chat para tirar dúvidas sobre o projeto

```bash
ia chat --session mediconnect --model llama3.1:8b
```

```
ia chat  modelo: llama3.1:8b | sessão: mediconnect
         TurboQuant: [balanced] ctx=8,192 tokens | gpu=max | temp=0.7

Você: como implementar LGPD no nosso backend FastAPI?

IA: Para adequação à LGPD em FastAPI, as principais áreas são:

1. **Minimização de dados** — revise cada endpoint com `response_model`
   para garantir que só retorna campos necessários...

2. **Direito ao esquecimento** — implemente endpoint DELETE /users/{id}
   que anonimiza ao invés de deletar (preserva integridade do histórico)...

[  [ctx] 12% do contexto usado (984 / 8,192 tokens)  ]

Você: /ctx
  Modelo      llama3.1:8b-instruct-q5_K_M
  Tokens      ~984
  Limite      6,144  (75% de 8,192)
  Uso         16% ████░░░░░░░░░░░░░░░░
```

---

### ShieldAuth

**Projeto:** Microsserviço de autenticação e autorização centralizada  
**Stack:** Python · FastAPI · Redis · PostgreSQL · Docker  
**Situação:** Auditoria de segurança externa identificou 3 críticos. Precisa corrigir em 48h.

#### 1. Auditoria profunda do módulo JWT

```bash
ia sec audit src/auth/jwt_handler.py --output relatorios/audit-jwt.md
```

```
Auditoria de Segurança: jwt_handler.py
──────────────────────────────────────────────────────────

Score de risco geral: 7.4/10 ⚠️

## Resumo Executivo
jwt_handler.py apresenta 2 vulnerabilidades críticas e 1 alta que
permitem, respectivamente: forjamento de tokens com algoritmo 'none'
e bypass de expiração via manipulação de claims.

## Findings

### CRÍTICO — A02 — Algoritmo 'none' aceito
  Linha ~18: jwt.decode(token, key, algorithms=["HS256", "none"])
  → O algoritmo 'none' permite criar tokens sem assinatura válida.
  Remediação: algorithms=["HS256"]  # nunca incluir 'none'

### CRÍTICO — A07 — exp claim não validado explicitamente
  Linha ~31: payload = jwt.decode(token, key, options={"verify_exp": False})
  → Tokens expirados são aceitos como válidos.
  Remediação: remover options= (jwt valida exp por padrão)

### ALTO — A02 — Secret fraco em desenvolvimento
  Linha ~8: SECRET = os.getenv("JWT_SECRET", "dev-secret-123")
  → Default previsível em produção se variável não configurada.
  Remediação: SECRET = os.environ["JWT_SECRET"]  # KeyError = fail-fast
```

#### 2. Revisão de segurança focada em todos os endpoints

```bash
ia code review src/routes/ --focus security --agent
```

#### 3. Indexar o projeto e fazer perguntas de impacto

```bash
ia rag index src/ --name shieldauth

ia rag query "quais funções verificam permissões de admin" --collection shieldauth
ia rag query "onde os tokens são armazenados em cache" --collection shieldauth
ia rag query "quais endpoints não têm autenticação" --collection shieldauth
```

```
Resposta: Os seguintes endpoints não possuem decorador de autenticação:
• POST /auth/register  (src/routes/auth.py:45) — correto por design
• GET  /health         (src/routes/health.py:12) — correto por design
• POST /auth/refresh   (src/routes/auth.py:89) — ⚠️ deveria validar refresh token
• GET  /admin/metrics  (src/routes/admin.py:23) — ⚠️ exposto sem proteção

Fontes: src/routes/auth.py · src/routes/admin.py · src/middleware/auth.py
```

#### 4. Gerar Docker Compose com Redis e PostgreSQL

```bash
ia devops compose \
  --services api,postgres,redis \
  --output docker-compose.yml
```

---

### LogiFleet

**Projeto:** Sistema de gestão de frota de veículos  
**Stack:** React 19 · Node.js · TypeScript · MongoDB · Socket.io  
**Situação:** Cresceu de 2 para 8 desenvolvedores. Precisam de documentação, testes e CI/CD.

#### 1. Explicar o sistema de rastreamento em tempo real

```bash
ia code explain src/tracking/TrackingService.ts
```

```
## O que faz
TrackingService gerencia conexões WebSocket de ~500 dispositivos GPS
simultâneos e distribui atualizações de posição para dashboards conectados.

## Fluxo
1. Dispositivo GPS → POST /telemetry (HTTP polling a cada 5s)
2. TrackingService.update() → salva no MongoDB + emite via Socket.io
3. Dashboard React → recebe evento 'vehicle:position' e atualiza mapa

## Padrão não-óbvio
• O Map<vehicleId, Socket[]> acumula sockets desconectados se o
  cleanup do evento 'disconnect' falhar. Ver linha ~89.
  Resultado: memory leak em produção após ~4h de operação.
```

#### 2. Gerar testes para o serviço crítico

```bash
ia code test src/tracking/TrackingService.ts \
             --output tests/unit/TrackingService.test.ts
```

#### 3. Refatorar componente React legacy com Devstral-2

```bash
ia code refactor src/components/FleetMap.jsx --agent \
                 --output src/components/FleetMap.tsx
```

```
! Modo agente: usando devstral-2 (híbrido GPU+CPU)
  [compressor] 18% reduzido (4,230 → 3,468 chars, ~1,085 tokens)

Refatoração: FleetMap.jsx → FleetMap.tsx
──────────────────────────────────────────────────────────
Mudanças principais:
• Convertido para TypeScript com tipos explícitos
• useState/useEffect substituídos por hook useFleetTracking() (extraído)
• Eliminado prop drilling de 4 níveis → Context API + useContext
• useCallback nos handlers de socket para evitar re-subscribe
• memo() no componente de marcador do mapa (re-render O(n) → O(1))
```

#### 4. Configurar CI/CD completo

```bash
# Pipeline principal
ia devops ci --platform github --lang node --deploy docker \
             --output .github/workflows/ci.yml

# Dockerfile otimizado
ia devops dockerfile --lang node --base slim --port 4000 --output Dockerfile
ia devops optimize Dockerfile  # reduz de 1.8GB para ~210MB

# Docker Compose para dev
ia devops compose --services api,mongodb,redis --output docker-compose.dev.yml
```

#### 5. Indexar o projeto inteiro para onboarding dos novos devs

```bash
# Indexar tudo
ia rag index . --name logifleet

# Perguntas de onboarding
ia rag query "como funciona o sistema de autenticação" --collection logifleet
ia rag query "quais são os eventos Socket.io disponíveis" --collection logifleet
ia rag query "como adicionar um novo tipo de alerta" --collection logifleet
ia rag query "onde está a lógica de cálculo de rota" --collection logifleet
```

#### 6. Chat de sessão longa para design de nova feature

```bash
ia chat --session logifleet-alerts --profile quality
```

```
Você: preciso implementar sistema de alertas para veículos parados
      há mais de 30 min em zona de risco. Como arquitetar?

IA: Boa questão. Vou propor uma abordagem em 3 camadas:

**1. Detecção (backend)**
  • Job periódico (cron a cada 2min) ou stream de eventos do MongoDB
  • Query: veículos com last_position.timestamp < now - 30min
             AND last_position.location dentro de polígono de risco
  • Use MongoDB geospatial: $geoWithin + $centerSphere

**2. Processamento de alertas**
  • AlertService.create() — deduplica por (vehicleId + zone) para não
    gerar alerta repetido a cada ciclo
  • Campos: vehicle_id, zone_id, started_at, severity, status

**3. Notificação**
  • Socket.io emit('alert:zone_risk', payload) para dashboards ativos
  • Fallback: webhook para sistema externo se dashboard offline

Quer que eu gere o código para a query geospatial?

Você: sim, gera o service completo

[  [ctx] 34% do contexto (2,087 / 6,144 tokens)  ]
```

---

## Configuração avançada

### Arquivo `.env`

```ini
# Servidor Ollama
IA_OLLAMA_HOST=http://127.0.0.1:11434
IA_OLLAMA_TIMEOUT=120

# Trocar modelo padrão de código por Devstral-2:
# IA_MODEL_CODE=devstral-2

# Modelos por domínio (sobrescreve os padrões)
# IA_MODEL_CODE=qwen2.5-coder:7b-instruct-q5_K_M
# IA_MODEL_CODE_AGENT=devstral-2
# IA_MODEL_GENERAL=llama3.1:8b-instruct-q5_K_M
# IA_MODEL_SECURITY=deepseek-r1:7b-qwen-distill-q5_K_M
# IA_MODEL_EMBED=nomic-embed-text:v1.5
# IA_MODEL_FAST=phi4-mini:3.8b-instruct-q8_0

# TurboQuant
# IA_TURBO_PROFILE=balanced       # turbo | balanced | quality
# IA_COMPRESSOR_MAX_CHARS=15000   # máx chars de código por request

# RAG
# IA_RAG_CHUNK_SIZE=1000
# IA_RAG_CHUNK_OVERLAP=150
# IA_RAG_TOP_K=5

# Cache de queries (24h padrão)
# IA_CACHE_TTL_SECONDS=86400
```

---

## Arquitetura interna

### ContextManager — gestão da janela de tokens

Quando uma conversa fica longa, o LLM esquece o início ou retorna erro.  
O ContextManager age automaticamente:

```
Uso < 60%  →  passa todas as mensagens sem alteração
60% – 85%  →  sliding window: remove mensagens mais antigas
> 85%      →  sumarização: resume o início com phi4-mini, injeta como contexto
```

Verificar uso em tempo real:
```bash
# Dentro do chat:
/ctx

  Modelo      llama3.1:8b-instruct-q5_K_M
  Tokens      ~3,201
  Limite      6,144  (75% de 8,192 tokens)
  Uso         52% ██████████░░░░░░░░░░
```

### TurboQuant — parâmetros de quantização

Cada modelo GGUF tem parâmetros ótimos diferentes para RTX 4070 Laptop.  
O TurboQuant configura `num_ctx`, `num_gpu`, `temperature`, `num_batch` e outros  
automaticamente para cada modelo e perfil, maximizando tokens/s sem estourar VRAM.

### Compressor — eficiência de tokens

Antes de enviar código ao LLM, o Compressor:
1. Remove linhas em branco redundantes e espaços de trailing
2. Extrai só a função/classe relevante de arquivos grandes
3. Trunca inteligentemente preservando início (estrutura) e fim (lógica recente)
4. Caches em disco (SHA-256, TTL 24h) para queries idênticas repetidas

```bash
# Ver compressão em ação dentro do chat:
/compress def foo():

    return 1


def bar():    pass

  Original: 48 chars / ~13 tokens | Comprimido: 31 chars | Redução: 35%
```

---

## Estrutura de arquivos

```
f:/projetos/Ia_local/
│
├── ia/                         # Pacote Python principal
│   ├── __init__.py
│   ├── main.py                 # Entry point do CLI `ia`
│   ├── config.py               # Configuração central (Pydantic Settings)
│   │
│   ├── core/
│   │   ├── ollama_client.py    # Cliente Ollama (streaming + TurboQuant + retry)
│   │   ├── context.py          # ContextManager (janela de tokens automática)
│   │   ├── turboq.py           # TurboQuant (perfis de quantização por modelo)
│   │   ├── compressor.py       # Compressor de código/prompts + QueryCache
│   │   ├── session.py          # Histórico de conversa (JSON persistente)
│   │   └── output.py           # Helpers Rich (tabelas, painéis, syntax)
│   │
│   ├── commands/
│   │   ├── chat.py             # `ia chat` — REPL interativo
│   │   ├── code.py             # `ia code` — review/explain/refactor/test
│   │   ├── sec.py              # `ia sec`  — scan OWASP + auditoria
│   │   ├── arch.py             # `ia arch` — análise de arquitetura
│   │   ├── devops.py           # `ia devops` — Dockerfile/CI/Compose
│   │   ├── rag.py              # `ia rag`   — index/query/list/drop
│   │   └── models.py           # `ia models` — list/pull/rm/recommend/status
│   │
│   ├── rag/
│   │   ├── loaders.py          # Carregamento de arquivos por tipo/linguagem
│   │   ├── indexer.py          # Ingestão ChromaDB (chunking por linguagem)
│   │   └── retriever.py        # LangChain RetrievalQA pipeline
│   │
│   └── prompts/
│       ├── coding.py           # System prompts: review, explain, refactor, test
│       ├── security.py         # System prompts: OWASP scan, auditoria
│       ├── architecture.py     # System prompts: análise arquitetural
│       └── devops.py           # System prompts: Dockerfile, CI, Compose
│
├── data/
│   ├── chroma_db/              # ChromaDB embedded (banco vetorial RAG)
│   ├── sessions/               # Históricos JSON de conversas nomeadas
│   ├── models/                 # Blobs GGUF dos modelos Ollama (no SSD)
│   └── query_cache/            # Cache em disco de queries (SHA-256, TTL 24h)
│
├── scripts/
│   ├── setup.ps1               # Setup completo PowerShell (recomendado)
│   └── setup.sh                # Setup Git Bash
│
├── tests/
│   ├── test_ollama_client.py   # Testes do cliente Ollama (6 testes)
│   ├── test_context.py         # Testes do ContextManager (9 testes)
│   ├── test_turboq.py          # Testes TurboQuant + Devstral-2 (16 testes)
│   ├── test_compressor.py      # Testes Compressor + QueryCache (16 testes)
│   ├── test_rag.py             # Testes do pipeline RAG (5 testes)
│   └── test_session.py         # Testes de sessão (4 testes)
│
├── pyproject.toml              # Pacote Python + entry point `ia`
├── .env                        # Config local (não versionado)
├── .env.example                # Template de configuração
├── .gitignore
└── README.md
```

---

## Desenvolvimento e testes

```bash
# Ativar ambiente virtual
.venv\Scripts\Activate.ps1    # PowerShell
source .venv/Scripts/activate  # Git Bash

# Executar todos os testes (50 testes)
pytest tests/ -v

# Executar testes específicos
pytest tests/test_turboq.py -v       # TurboQuant + Devstral-2
pytest tests/test_compressor.py -v   # Compressor + Cache
pytest tests/test_context.py -v      # ContextManager

# Verificar CLI
ia --help
ia --version
ia models status

# Adicionar novo modelo ao TurboQuant:
# Editar ia/core/turboq.py → adicionar entrada em _PROFILES{}
# Adicionar teste em tests/test_turboq.py

# Adicionar novo comando:
# 1. Criar ia/commands/novo.py com app = typer.Typer(...)
# 2. Registrar em ia/main.py: app.add_typer(novo.app, name="novo")
# 3. Adicionar prompts em ia/prompts/novo.py se necessário
```
