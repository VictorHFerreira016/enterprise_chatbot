import sys
import time
from pathlib import Path
from collections import Counter
import streamlit as st

root_path = Path(__file__).parent.parent
sys.path.append(str(root_path))

from main import DocumentPipeline
from config import settings

TOP_K_RESULTS = 5
NAMESPACE_DB  = "documentos_principais"

SUPPORTED_TYPES = {
    "pdf":  "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt":  "text/plain",
    "csv":  "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "md":   "text/markdown",
}

st.set_page_config(
    page_title="Corporate AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.stApp {
    background-color: #0a0c10;
    background-image:
        radial-gradient(ellipse at 20% 0%, rgba(0,200,120,0.06) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 100%, rgba(0,120,255,0.05) 0%, transparent 60%);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
    background: #111318;
    border-bottom: 1px solid #1e2330;
    padding: 0 8px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    color: #4a5568;
    padding: 14px 22px;
    border-bottom: 2px solid transparent;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: #00e676 !important;
    border-bottom: 2px solid #00e676 !important;
    background: transparent !important;
}

/* Metric cards */
.metric-card {
    background: #111318;
    border: 1px solid #1e2330;
    border-radius: 8px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #00e676, transparent);
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2rem;
    font-weight: 600;
    color: #00e676;
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    color: #4a5568;
    text-transform: uppercase;
    margin-top: 6px;
}

/* Upload zone */
.upload-hint {
    background: #111318;
    border: 1px dashed #1e2330;
    border-radius: 8px;
    padding: 24px;
    text-align: center;
    color: #4a5568;
    font-size: 0.85rem;
    margin-bottom: 16px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #111318 !important;
    border: 1px solid #1e2330;
    border-radius: 8px;
    margin-bottom: 8px;
}

/* Source badges */
.source-badge {
    display: inline-block;
    background: rgba(0,230,118,0.08);
    border: 1px solid rgba(0,230,118,0.2);
    border-radius: 4px;
    padding: 4px 10px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #00e676;
    margin: 2px;
}

/* Section headers */
.section-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    color: #4a5568;
    text-transform: uppercase;
    border-bottom: 1px solid #1e2330;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Status pill */
.status-ok {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,230,118,0.08);
    border: 1px solid rgba(0,230,118,0.25);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #00e676;
}
.dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00e676;
    display: inline-block;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0a0c10; }
::-webkit-scrollbar-thumb { background: #1e2330; border-radius: 2px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    return DocumentPipeline(force_reingest=False)

pipeline = load_pipeline()

if "messages"        not in st.session_state: st.session_state.messages        = []
if "query_scores"    not in st.session_state: st.session_state.query_scores    = []  
if "response_times"  not in st.session_state: st.session_state.response_times  = []  
if "sources_used"    not in st.session_state: st.session_state.sources_used    = []  
if "total_queries"   not in st.session_state: st.session_state.total_queries   = 0
if "null_responses"  not in st.session_state: st.session_state.null_responses  = 0

col_title, col_status = st.columns([5, 1])
with col_title:
    st.markdown("## 🤖 Corporate AI Chatbot")
with col_status:
    st.markdown(
        '<div style="padding-top:10px">'
        '<span class="status-ok"><span class="dot"></span> ONLINE</span>'
        '</div>',
        unsafe_allow_html=True
    )

tab_chat, tab_upload, tab_analytics = st.tabs([
    "💬  CHAT",
    "📂  UPLOAD DE DOCUMENTOS",
    "📊  ANALYTICS",
])

with tab_chat:
    st.markdown('<div class="section-title">Conversa com os documentos</div>', unsafe_allow_html=True)

    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if (
                    msg["role"] == "assistant"
                    and msg.get("metadata", {}).get("sources")
                ):
                    sources_html = "".join(
                        f'<span class="source-badge">'
                        f'{doc["title"]} · {doc["score"]:.0%}'
                        f'</span>'
                        for doc in msg["metadata"]["sources"]
                    )
                    st.markdown(
                        f'<div style="margin-top:10px">'
                        f'<div class="section-title" style="margin-bottom:8px">📚 fontes</div>'
                        f'{sources_html}</div>',
                        unsafe_allow_html=True
                    )

    user_input = st.chat_input("Faça uma pergunta sobre os documentos...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.total_queries += 1

        with st.chat_message("assistant"):
            with st.spinner("Processando..."):
                try:
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                        if m["role"] in ("user", "assistant")
                    ]

                    t0 = time.time()
                    result = pipeline.query_with_llm(
                        query=user_input,
                        namespace=NAMESPACE_DB,
                        top_k=TOP_K_RESULTS,
                        history=history # type: ignore
                    )
                    elapsed = time.time() - t0

                    response_text = result["answer"]
                    sources = result.get("sources", [])

                    st.session_state.response_times.append(elapsed)

                    if sources:
                        avg_score = sum(s.get("score", 0) for s in sources) / len(sources)
                        st.session_state.query_scores.append(avg_score)
                        for s in sources:
                            title = s.get("metadata", {}).get("title", "Doc")
                            st.session_state.sources_used.append(title)
                    else:
                        st.session_state.null_responses += 1

                    metadata = {
                        "sources": [
                            {
                                "title": r.get("metadata", {}).get("title", "Doc"),
                                "score": r.get("score", 0),
                            }
                            for r in sources
                        ]
                    }

                except Exception as e:
                    response_text = f"⚠️ Erro de sistema: {str(e)}"
                    metadata     = {}

                st.write(response_text)

                if metadata.get("sources"):
                    sources_html = "".join(
                        f'<span class="source-badge">'
                        f'{doc["title"]} · {doc["score"]:.0%}'
                        f'</span>'
                        for doc in metadata["sources"]
                    )
                    st.markdown(
                        f'<div style="margin-top:10px">'
                        f'<div class="section-title" style="margin-bottom:8px">📚 fontes</div>'
                        f'{sources_html}</div>',
                        unsafe_allow_html=True
                    )

                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text, "metadata": metadata}
                )
                st.rerun()

with tab_upload:
    st.markdown('<div class="section-title">Adicionar documentos ao knowledge base</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="upload-hint">'
        '📎 Arraste arquivos ou clique para selecionar<br>'
        '<span style="font-size:0.75rem;color:#2d3748">PDF · DOCX · TXT · CSV · XLSX · MD</span>'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        label="Selecione os documentos",
        type=list(SUPPORTED_TYPES.keys()),
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        force_reingest = st.toggle("Forçar reprocessamento", value=False,
                                   help="Reprocessa mesmo documentos já indexados")
    with col_opt2:
        namespace_input = st.text_input("Namespace", value=NAMESPACE_DB,
                                        help="Separação lógica no VectorDB")

    if uploaded_files:
        st.markdown(
            f'<div style="font-family:IBM Plex Mono,monospace;font-size:0.75rem;'
            f'color:#4a5568;margin:8px 0">'
            f'{len(uploaded_files)} arquivo(s) selecionado(s)</div>',
            unsafe_allow_html=True
        )

        for f in uploaded_files:
            size_kb = len(f.getvalue()) / 1024
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:8px 12px;background:#111318;border:1px solid #1e2330;'
                f'border-radius:4px;margin:2px 0;font-size:0.8rem">'
                f'<span style="color:#e2e8f0">{f.name}</span>'
                f'<span style="font-family:IBM Plex Mono,monospace;color:#4a5568">'
                f'{size_kb:.1f} KB</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("⬆️ Processar e Indexar", use_container_width=True, type="primary"):
            docs_dir = settings.DOCS_DIR
            saved, errors = 0, 0

            progress_bar = st.progress(0, text="Salvando arquivos...")

            for i, uploaded_file in enumerate(uploaded_files):
                dest = docs_dir / uploaded_file.name
                try:
                    dest.write_bytes(uploaded_file.getvalue())
                    saved += 1
                except Exception as e:
                    st.error(f"Erro ao salvar {uploaded_file.name}: {e}")
                    errors += 1
                progress_bar.progress((i + 1) / len(uploaded_files),
                                      text=f"Salvando {uploaded_file.name}...")

            progress_bar.progress(1.0, text="Indexando no VectorDB...")

            try:
                # ── Usa o pipeline já carregado em cache (mesmo objeto do chat)
                # para garantir que o ChromaDB compartilhado contenha TODOS os docs.
                # Se force_reingest, reseta temporariamente os metadados de controle.
                if force_reingest:
                    pipeline.document_ingestion.force_reingest = True
                    pipeline.document_ingestion.processed_docs = {}

                stats = pipeline.process_local_directory(
                    directory=docs_dir,
                    namespace=namespace_input,
                )

                if force_reingest:
                    pipeline.document_ingestion.force_reingest = False

                progress_bar.empty()

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-value">{stats.get("processed_files", 0)}</div>'
                        f'<div class="metric-label">Chunks indexados</div></div>',
                        unsafe_allow_html=True
                    )
                with c2:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-value">{stats.get("total_chunks", 0)}</div>'
                        f'<div class="metric-label">Total de chunks</div></div>',
                        unsafe_allow_html=True
                    )
                with c3:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-value">{stats.get("errors", 0)}</div>'
                        f'<div class="metric-label">Erros</div></div>',
                        unsafe_allow_html=True
                    )

                st.success(f"✅ {saved} arquivo(s) salvo(s) e indexado(s) com sucesso.")

            except Exception as e:
                progress_bar.empty()
                st.error(f"❌ Erro na indexação: {e}")

    st.divider()

    st.markdown('<div class="section-title">Documentos já no knowledge base</div>', unsafe_allow_html=True)

    docs_dir = settings.DOCS_DIR
    existing = sorted(docs_dir.glob("*")) if docs_dir.exists() else []

    if not existing:
        st.markdown(
            '<div style="color:#4a5568;font-size:0.85rem;padding:12px">Nenhum documento encontrado.</div>',
            unsafe_allow_html=True
        )
    else:
        for fp in existing:
            if fp.is_file():
                size_kb = fp.stat().st_size / 1024
                col_name, col_size, col_del = st.columns([5, 1, 1])
                with col_name:
                    st.markdown(
                        f'<span style="font-size:0.83rem;color:#a0aec0">{fp.name}</span>',
                        unsafe_allow_html=True
                    )
                with col_size:
                    st.markdown(
                        f'<span style="font-family:IBM Plex Mono,monospace;'
                        f'font-size:0.75rem;color:#4a5568">{size_kb:.1f} KB</span>',
                        unsafe_allow_html=True
                    )
                with col_del:
                    if st.button("🗑", key=f"del_{fp.name}",
                                 help=f"Remover {fp.name}"):
                        try:
                            fp.unlink()
                            st.success(f"{fp.name} removido.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erro: {e}")

with tab_analytics:
    st.markdown('<div class="section-title">Métricas do sistema</div>', unsafe_allow_html=True)

    refresh = st.button("🔄 Atualizar métricas")

    st.markdown('<div class="section-title" style="margin-top:24px">VectorDB — ChromaDB</div>', unsafe_allow_html=True)

    try:
        db_stats = pipeline.get_stats()
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{db_stats.get("total_vectors", 0):,}</div>'
                f'<div class="metric-label">Vetores armazenados</div></div>',
                unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{db_stats.get("collection_name", "—")}</div>'
                f'<div class="metric-label">Collection</div></div>',
                unsafe_allow_html=True
            )
        with c3:
            persist_path = str(db_stats.get("persist_dir", "—"))
            short_path = "..." + persist_path[-20:] if len(persist_path) > 20 else persist_path
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value" style="font-size:1rem">{short_path}</div>'
                f'<div class="metric-label">Diretório de persistência</div></div>',
                unsafe_allow_html=True
            )
    except Exception as e:
        st.error(f"Erro ao obter stats do VectorDB: {e}")

    st.markdown('<div class="section-title" style="margin-top:32px">Retrieval — Sessão atual</div>', unsafe_allow_html=True)

    total_q     = st.session_state.total_queries
    scores      = st.session_state.query_scores
    times       = st.session_state.response_times
    null_resp   = st.session_state.null_responses
    sources_all = st.session_state.sources_used

    avg_score     = sum(scores) / len(scores) if scores else 0
    avg_time      = sum(times)  / len(times)  if times  else 0
    hit_rate      = ((total_q - null_resp) / total_q * 100) if total_q > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{total_q}</div>'
            f'<div class="metric-label">Queries realizadas</div></div>',
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{avg_score:.0%}</div>'
            f'<div class="metric-label">Score médio de recuperação</div></div>',
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{avg_time:.1f}s</div>'
            f'<div class="metric-label">Tempo médio de resposta</div></div>',
            unsafe_allow_html=True
        )
    with c4:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{hit_rate:.0f}%</div>'
            f'<div class="metric-label">Taxa de acerto (hit rate)</div></div>',
            unsafe_allow_html=True
        )

    if scores:
        st.markdown('<div class="section-title" style="margin-top:32px">Distribuição de scores por query</div>', unsafe_allow_html=True)
        import pandas as pd
        score_df = pd.DataFrame({
            "Query #": list(range(1, len(scores) + 1)),
            "Score médio": scores
        })
        st.line_chart(score_df.set_index("Query #"), color="#00e676")

    if times:
        st.markdown('<div class="section-title" style="margin-top:32px">Tempo de resposta por query (s)</div>', unsafe_allow_html=True)
        import pandas as pd
        time_df = pd.DataFrame({
            "Query #": list(range(1, len(times) + 1)),
            "Tempo (s)": times
        })
        st.bar_chart(time_df.set_index("Query #"), color="#3b82f6")

    if sources_all:
        st.markdown('<div class="section-title" style="margin-top:32px">Documentos mais citados</div>', unsafe_allow_html=True)
        import pandas as pd
        source_counts = Counter(sources_all)
        source_df = pd.DataFrame(
            source_counts.most_common(10),
            columns=["Documento", "Citações"]
        ).set_index("Documento")
        st.bar_chart(source_df, color="#00e676")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Limpar métricas da sessão", type="secondary"):
        st.session_state.query_scores   = []
        st.session_state.response_times = []
        st.session_state.sources_used   = []
        st.session_state.total_queries  = 0
        st.session_state.null_responses = 0
        st.success("Métricas resetadas.")
        st.rerun()