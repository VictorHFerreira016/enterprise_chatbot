# 🤖 Corporate AI Chatbot — RAG Pipeline

**Chatbot corporativo com RAG (Retrieval-Augmented Generation)** para responder perguntas baseadas em documentos internos da empresa, utilizando ChromaDB como vector store, embeddings multilíngues e LLM via Groq.

---

## 🧠 Visão Geral

Este projeto implementa um **pipeline RAG completo** para uso corporativo. O sistema permite que usuários façam perguntas em linguagem natural e recebam respostas fundamentadas em documentos internos (manuais, contratos, políticas, catálogos, etc.), sem "alucinações" — o modelo só responde com base no que está nos documentos.

```
Usuário faz pergunta
        ↓
Geração do embedding da query
        ↓
Busca vetorial no ChromaDB (top-K chunks mais similares)
        ↓
Contexto + pergunta enviados ao LLM (Groq / LLaMA 3.3)
        ↓
Resposta fundamentada nos documentos
```

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                        Interface Layer                       │
│         Streamlit UI (interface.py)  │  FastAPI (api.py)    │
└───────────────────────┬─────────────────────────┬───────────┘
                        │                         │
┌───────────────────────▼─────────────────────────▼───────────┐
│                     DocumentPipeline (main.py)               │
│                                                              │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐  │
│  │  Ingestion  │  │TextProcessor │  │  EmbeddingService  │  │
│  │ (ingestion) │  │(text_process)│  │   (embeddings.py)  │  │
│  └──────┬──────┘  └──────┬───────┘  └─────────┬──────────┘  │
│         │                │                     │             │
│  ┌──────▼──────────────────────────────────────▼──────────┐  │
│  │              VectorStoreManager (vectordb.py)          │  │
│  │                     ChromaDB                           │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │                LLMService (llm_service.py)             │  │
│  │               Groq API — LLaMA 3.3 70B                 │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Stack Tecnológica

**LLM** | Groq API — LLaMA 3.3 70B Versatile 
**Embeddings** | `sentence-transformers` — `paraphrase-multilingual-MiniLM-L12-v2` (384d) 
**Vector Store** | ChromaDB (persistente, cosine similarity) 
**Text Splitting** | LangChain `RecursiveCharacterTextSplitter` 
**API** | FastAPI + Uvicorn 
**Interface** | Streamlit 
**Config** | Pydantic Settings + `.env` 
**Containerização** | Docker + Docker Compose 

---

## 📁 Estrutura do Projeto

```
corporate-ai-chatbot/
│
├── api/
│   └── api.py                  # FastAPI — endpoints REST
│
├── interface/
│   └── interface.py            # Streamlit — UI web
│
├── pre_processing/
│   ├── documents/              # Documentos a serem indexados
│   └── scripts/
│       ├── __init__.py
│       ├── ingestion.py        # Leitura e chunking de documentos
│       ├── embeddings.py       # Geração de embeddings (SBERT)
│       └── text_processing.py  # Normalização e limpeza de texto
│
├── rag/
│   └── llm_service.py          # Integração com Groq LLM
│
├── chroma_db/                  # Persistência do ChromaDB (gerado automaticamente)
├── logs/                       # Logs de execução (gerado automaticamente)
├── metadata/                   # Controle de documentos já indexados
│
├── main.py                     # Pipeline principal (DocumentPipeline)
├── vectordb.py                 # VectorStoreManager — abstração do ChromaDB
├── config.py                   # Configurações centralizadas (Pydantic Settings)
├── requirements.txt            # Dependências Python
├── docker-compose.yml          # Orquestração dos serviços
├── Dockerfile                  # Imagem Docker
└── .env                        # Variáveis de ambiente (não versionado)
```

---

## ✅ Pré-requisitos

- Python **3.10+**
- Docker e Docker Compose (para execução via container)
- Conta e API Key na Groq (gratuito)

---

## ⚙️ Configuração

### 1. Clone o repositório

```bash
git clone https://github.com/VictorHFerreira016/enterprise_chatbot.git
cd enterprise_chatbot
```

### 2. Configure o arquivo `.env`

Crie um arquivo `.env` na raiz do projeto com base no exemplo abaixo:

```env
# ── LLM ──────────────────────────────────────────
GROQ_API_KEY=sua_chave_aqui
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TEMPERATURE=0.7

# ── Chunking ──────────────────────────────────────
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# ── ChromaDB ──────────────────────────────────────
CHROMA_COLLECTION_NAME=documents
```

> 💡 Obtenha sua API Key gratuita em [console.groq.com](https://console.groq.com/)

### 3. Adicione seus documentos

Coloque os arquivos que deseja indexar na pasta:

```
pre_processing/documents/
```

Formatos suportados: `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.csv`, `.xlsx`, `.xls`

---

## 🐍 Como Rodar — Ambiente Local

### 1. Crie e ative um ambiente virtual

```bash
# Criar
python -m venv venv

# Ativar — Linux/macOS
source venv/bin/activate

# Ativar — Windows
venv\Scripts\activate
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Indexe os documentos

```bash
python main.py
```

Esse comando processa todos os documentos em `pre_processing/documents/`, gera os embeddings e armazena os vetores no ChromaDB local.

### 4. Suba a API (FastAPI)

```bash
uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload
```

API disponível em: [http://localhost:8000](http://localhost:8000)  
Documentação interativa: [http://localhost:8000/docs](http://localhost:8000/docs)

### 5. Suba a Interface (Streamlit) — em outro terminal

```bash
streamlit run interface/interface.py
```

Interface disponível em: [http://localhost:8501](http://localhost:8501)

---

## 🐳 Como Rodar — Docker

A forma mais simples de rodar o projeto completo com um único comando.

### 1. Build e inicialização

```bash
docker-compose up --build
```

### 2. Somente inicialização (após primeiro build)

```bash
docker-compose up
```

### 3. Rodar em segundo plano

```bash
docker-compose up -d
```

### 4. Parar os serviços

```bash
docker-compose down
```

### 5. Ver logs em tempo real

```bash
# Todos os serviços
docker-compose logs -f

# Somente a API
docker-compose logs -f api

# Somente a interface
docker-compose logs -f streamlit
```

### Serviços disponíveis após subir o Docker:

| Serviço | URL |
|---|---|
| **FastAPI** | [http://localhost:8000](http://localhost:8000) |
| **Swagger UI** | [http://localhost:8000/docs](http://localhost:8000/docs) |
| **Streamlit** | [http://localhost:8501](http://localhost:8501) |

> ⚠️ O Streamlit depende da API estar healthy. O Docker Compose já cuida disso automaticamente via `healthcheck`.

---

## 📡 Endpoints da API

### `GET /health`
Verifica se a API e o pipeline estão prontos.

```json
{ "status": "ok", "pipeline_ready": true }
```

### `GET /stats`
Retorna estatísticas do vector store.

```json
{
  "collection_name": "documents",
  "total_vectors": 342,
  "persist_dir": "/app/chroma_db"
}
```

### `POST /query`
Faz uma pergunta aos documentos indexados.

**Request:**
```json
{
  "query": "Qual é a política de garantia para produtos eletrônicos?",
  "namespace": "documentos_principais",
  "top_k": 5,
  "history": []
}
```

**Response:**
```json
{
  "answer": "De acordo com a política de garantia da empresa...",
  "sources": [
    {
      "id": "abc123",
      "score": 0.87,
      "metadata": { "title": "politica_garantia.pdf", ... }
    }
  ]
}
```

### `POST /ingest`
Dispara a ingestão dos documentos da pasta configurada.

```json
{
  "namespace": "documentos_principais",
  "force_reingest": false
}
```

### `DELETE /namespace`
Remove todos os vetores de um namespace.

```json
{ "namespace": "documentos_principais" }
```

---

## 🖥️ Interface Web (Streamlit)

A interface possui **3 abas**:

### 💬 Chat
- Conversa em linguagem natural com os documentos indexados
- Histórico de mensagens com suporte a conversas multi-turno
- Exibição das fontes utilizadas com score de similaridade

### 📂 Upload de Documentos
- Upload de múltiplos arquivos diretamente pela interface
- Opção de forçar reprocessamento de documentos já indexados
- Seleção de namespace para organização lógica
- Lista dos documentos já presentes no knowledge base com opção de remoção

### 📊 Analytics
- Métricas em tempo real da sessão atual
- Score médio de recuperação por query
- Tempo médio de resposta
- Taxa de acerto (hit rate)
- Gráficos de distribuição de scores e tempos de resposta
- Ranking dos documentos mais citados

---

## 🔄 Pipeline RAG — Fluxo Completo

```
INGESTÃO                          QUERY
─────────                         ─────
Arquivo (.pdf, .docx, etc.)       Pergunta do usuário
      ↓                                 ↓
Extração de texto               Normalização do texto
      ↓                                 ↓
Normalização                   Geração do embedding
      ↓                           (SBERT Multilingual)
Chunking (500 chars,                    ↓
overlap 50)                    Busca vetorial no
      ↓                          ChromaDB (cosine)
Geração de embeddings                   ↓
(SBERT Multilingual)            Top-K chunks (default=5)
      ↓                                 ↓
Upsert no ChromaDB         Montagem do contexto + histórico
(por namespace)                         ↓
                              LLM (Groq / LLaMA 3.3 70B)
                                        ↓
                              Resposta fundamentada + fontes
```

---

## 📄 Formatos de Documento Suportados

| Formato | Extensão | Processamento |
|---|---|---|
| PDF | `.pdf` | PyPDF2 |
| Word | `.docx`, `.doc` | python-docx |
| Texto | `.txt`, `.md` | Leitura direta (UTF-8/Latin-1) |
| Planilha | `.xlsx`, `.xls` | pandas + openpyxl |
| CSV | `.csv` | pandas |

---

## 🔐 Variáveis de Ambiente

| Variável | Obrigatória | Padrão | Descrição |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | Chave da API Groq |
| `GROQ_MODEL` | ❌ | `llama-3.3-70b-versatile` | Modelo LLM |
| `GROQ_TEMPERATURE` | ❌ | `0.7` | Temperatura de geração |
| `CHUNK_SIZE` | ❌ | `500` | Tamanho dos chunks (caracteres) |
| `CHUNK_OVERLAP` | ❌ | `50` | Overlap entre chunks |
| `CHROMA_COLLECTION_NAME` | ❌ | `documents` | Nome da collection no ChromaDB |

---

## 🚀 Melhorias Futuras

- [ ] **Reranking** — Implementar um reranker (ex: `cross-encoder`) para melhorar a qualidade dos chunks recuperados antes de enviar ao LLM
- [ ] **Streaming** — Respostas em stream via Server-Sent Events (SSE) para melhor UX
- [ ] **Autenticação** — Adicionar JWT ou API Key na FastAPI para acesso controlado
- [ ] **Múltiplos namespaces no chat** — Permitir ao usuário selecionar qual base de documentos consultar
- [ ] **Suporte a imagens em PDFs** — OCR com `pytesseract` para PDFs escaneados
- [ ] **Avaliação automática do RAG** — Implementar métricas como RAGAS (faithfulness, answer relevancy, context recall)
- [ ] **Cache de embeddings** — Evitar reprocessar chunks já conhecidos de forma mais granular
- [ ] **Integração com Google Drive** — Ingestão automática de documentos via Drive API (estrutura já prevista no `.env`)

---

## 👨‍💻 Autor

Desenvolvido como projeto de portfólio em **Engenharia de IA**.

> Tecnologias: Python · FastAPI · Streamlit · ChromaDB · LangChain · Groq · Docker · Pydantic · SentenceTransformers