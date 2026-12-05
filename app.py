"""ChatPDF: chat with your PDFs and get answers that cite the exact page."""

from __future__ import annotations

import html
import os
import uuid
from pathlib import Path

import streamlit as st

from rag import HybridRetriever
from rag.answer import cited_sources, condense_question, extractive_answer, stream_llm_answer
from rag.index import IndexStats, build_index, index_key
from rag.llm import PROVIDERS, LLMError, list_models, make_llm, provider_base_url
from rag.query import contextualize_query, is_follow_up
from rag.rate_limit import SlidingWindowLimiter

SAMPLE_PDF = Path(__file__).parent / "sample_docs" / "brightwave_employee_handbook.pdf"
SAMPLE_QUESTIONS = [
    "How many days of annual leave do I get?",
    "Can I work remotely from another country?",
    "What is the learning budget, and do AWS certifications count against it?",
    "Which AI tools am I allowed to use?",
]
TOP_K = 5
MAX_QUESTION_CHARS = 1000

st.set_page_config(page_title="ChatPDF · Chat with your PDFs", page_icon="📄", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1100px;}
      .hero h1 {font-size: 2.1rem; margin-bottom: 0.2rem;}
      .hero p {color: #6b7280; margin-top: 0;}
      .badge {display:inline-block; padding:2px 10px; margin:2px 6px 2px 0; border-radius:999px;
              background:#eef2ff; color:#3730a3; font-size:0.8rem; font-weight:600;}
      .source-card {border:1px solid #e5e7eb; border-radius:10px; padding:10px 14px; margin-bottom:8px;
                    background:#fafafa; font-size:0.88rem; line-height:1.45;}
      .source-card .meta {color:#4b5563; font-weight:600; margin-bottom:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- settings ----------

def get_setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets, then the environment."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # no secrets file configured
        value = ""
    return str(value or os.environ.get(name, default))


def get_int_setting(name: str, default: int) -> int:
    try:
        return int(get_setting(name, str(default)))
    except ValueError:
        return default


# ---------- indexing ----------
# The index is shared across sessions and keyed by a SHA-256 of each file, so Streamlit
# doesn't re-hash megabytes of PDF bytes on every rerun. Entries are bounded and expire
# so a public deployment can't grow memory without limit.

@st.cache_resource(
    show_spinner=False,
    max_entries=get_int_setting("INDEX_CACHE_MAX_ENTRIES", 8),
    ttl=get_int_setting("INDEX_CACHE_TTL_SECONDS", 3600),
)
def cached_index(
    key: tuple[tuple[str, str], ...], _files: list[tuple[str, bytes]]
) -> tuple[HybridRetriever | None, IndexStats]:
    return build_index(_files)


# ---------- provider, API key and owner-key limits ----------

def get_api_key(provider_id: str) -> tuple[str, bool]:
    """Return (key, is_owner_key) for this provider. A key typed by the visitor always wins.

    Each provider has its own key field and setting, so a key is only ever sent to its own provider.
    """
    key = st.session_state.get(f"api_key_{provider_id}", "").strip()
    if key:
        return key, False
    key_env = PROVIDERS[provider_id].key_env
    owner_key = get_setting(key_env) if key_env else ""
    return owner_key, bool(owner_key)


@st.cache_data(ttl=600, show_spinner=False)
def available_models(provider_id: str, api_key: str, base_url: str | None) -> list[str]:
    """The provider's own model list, cached for 10 minutes. Errors aren't cached, so a fix shows at once."""
    return list_models(provider_id, api_key, base_url)


@st.cache_resource
def owner_key_limiters(per_session: int, per_hour: int) -> tuple[SlidingWindowLimiter, SlidingWindowLimiter]:
    """Process-wide limiters for questions answered with the host's key."""
    return (SlidingWindowLimiter(per_session, window_seconds=24 * 3600),
            SlidingWindowLimiter(per_hour, window_seconds=3600))


def owner_key_allowed() -> bool:
    """True if this question may use the host's key. Checks the session cap, then the global hourly cap."""
    session_limiter, global_limiter = owner_key_limiters(
        get_int_setting("OWNER_KEY_MAX_PER_SESSION", 10),
        get_int_setting("OWNER_KEY_MAX_PER_HOUR", 60),
    )
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    return session_limiter.try_acquire(st.session_state.session_id) and global_limiter.try_acquire("all")


# ---------- sidebar ----------

with st.sidebar:
    st.header("1 · Add documents")
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    use_sample = st.toggle("Use the sample handbook", value=not uploads,
                           help="A fictional 6-page employee handbook, so you can try the app right away.")

    st.header("2 · Answer engine")
    provider_id = st.selectbox(
        "AI provider", list(PROVIDERS), key="provider",
        format_func=lambda p: PROVIDERS[p].label + (" (free option)" if PROVIDERS[p].free else ""),
    )
    provider = PROVIDERS[provider_id]
    st.caption(f"{provider.note} [{'Get a key' if provider.key_env else 'Download Ollama'}]({provider.key_url})")
    if provider.key_env:
        st.text_input(
            f"{provider.label} API key (optional)", type="password", key=f"api_key_{provider_id}",
            help=f"Stays in this browser session and is only sent to {provider.label}. "
                 "Without a key, ChatPDF runs in free mode and returns the most relevant passages.",
        )
    api_key, is_owner_key = get_api_key(provider_id)
    has_access = bool(api_key) or provider.key_env is None
    base_url = provider_base_url(provider_id)

    models = list(provider.suggested_models)
    if has_access and provider.base_url:
        try:
            models = available_models(provider_id, api_key, base_url) or models
        except LLMError as exc:
            st.caption(f"Couldn't load the model list: {exc}")
    model = st.selectbox("Model", models, key=f"model_{provider_id}") if models else ""
    custom_model = st.text_input("Or type a model id", key=f"custom_model_{provider_id}",
                                 placeholder="e.g. a model from the provider's catalogue")
    model = custom_model.strip() or model or ""

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

files: list[tuple[str, bytes]] = [(f.name, f.getvalue()) for f in uploads or []]
if use_sample and SAMPLE_PDF.exists():
    files.insert(0, (SAMPLE_PDF.name, SAMPLE_PDF.read_bytes()))

llm_ready = has_access and bool(model)
llm = make_llm(provider_id, api_key, model, base_url) if llm_ready else None

# ---------- header ----------

st.markdown(
    '<div class="hero"><h1>📄 ChatPDF</h1>'
    "<p>Ask questions about your PDFs. Every answer cites the document and page it came from.</p></div>",
    unsafe_allow_html=True,
)

if not files:
    st.info("Upload a PDF in the sidebar, or switch on the sample handbook to try it.")
    st.stop()

with st.spinner("Reading and indexing your documents…"):
    retriever, stats = cached_index(index_key(files), files)

for name, reason in stats["skipped"]:
    st.warning(f"**{name}** was skipped: {reason}.")
if retriever is None:
    st.error("None of the uploaded PDFs could be read. See the messages above.")
    st.stop()

cols = st.columns(4)
cols[0].metric("Documents", stats["docs"])
cols[1].metric("Pages", stats["pages"])
cols[2].metric("Chunks", stats["chunks"])
cols[3].metric("Answers by", model if llm_ready else "Free mode")
st.caption(f"Retrieval: {retriever.mode}. Mode: "
           + (f"{provider.label} writes the answer from the retrieved passages." if llm_ready
              else "free mode, no API key; pick a provider and add a key in the sidebar for written answers."))

# ---------- chat ----------

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources: list[dict], cited_tags: list[str]) -> None:
    if cited_tags:
        st.markdown("".join(
            f'<span class="badge">{html.escape(s["tag"])} · {html.escape(s["doc"])}, p. {s["page"]}</span>'
            for s in sources if s["tag"] in cited_tags
        ), unsafe_allow_html=True)
    with st.expander(f"Retrieved passages ({len(sources)})"):
        for s in sources:
            st.markdown(
                f'<div class="source-card"><div class="meta">[{s["tag"]}] {html.escape(s["doc"])} · page {s["page"]}</div>'
                f'{html.escape(s["text"]).replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True,
            )


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"], msg.get("cited", []))

question = st.chat_input("Ask a question about your documents…", max_chars=MAX_QUESTION_CHARS)

if not st.session_state.messages and not question and use_sample:
    suggestions = st.empty()
    with suggestions.container():
        st.write("**Try one of these:**")
        qcols = st.columns(2)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if qcols[i % 2].button(q, use_container_width=True, key=f"sample_q_{i}"):
                question = q
    if question:
        suggestions.empty()

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Whether Claude may be used for this question. Checked lazily, at most once, so a
    # question that needs no API call doesn't count against the host-key limits.
    _permit: dict[str, bool] = {}

    def llm_permitted() -> bool:
        if "ok" not in _permit:
            _permit["ok"] = llm_ready and (not is_owner_key or owner_key_allowed())
        return _permit["ok"]

    # Follow-ups ("can I carry them over?") are searched with the conversation's context:
    # rewritten by Claude when available, otherwise prefixed with the previous question.
    search_query = question
    if history and is_follow_up(question):
        rewritten = None
        if llm is not None and llm_permitted():
            with st.spinner("Understanding your follow-up…"):
                rewritten = condense_question(question, history, llm)
        search_query = rewritten or contextualize_query(question, history)

    results = retriever.search(search_query, k=TOP_K)
    sources = [{"tag": f"S{i}", "doc": r.chunk.doc_name, "page": r.chunk.page_number, "text": r.chunk.text}
               for i, r in enumerate(results, start=1)]
    use_llm = bool(results) and llm_permitted()

    with st.chat_message("assistant"):
        if search_query != question:
            st.caption(f"Searched for: {search_query}")
        if not results:
            answer = "I couldn't find anything about that in your documents. Try rephrasing with different keywords."
            st.markdown(answer)
        elif use_llm and llm is not None:
            try:
                streamed = st.write_stream(stream_llm_answer(question, results, llm, history))
                answer = streamed if isinstance(streamed, str) else "".join(map(str, streamed))
            except LLMError as exc:
                st.error(str(exc))
                answer = extractive_answer(search_query, results)
                st.markdown("Showing the most relevant passages instead:\n\n" + answer)
        else:
            if llm_ready:  # only reachable when the host's key hit its limit
                st.info("This demo's shared question limit has been reached, so this answer uses free mode. "
                        "Add your own Anthropic API key in the sidebar for written answers.")
            answer = extractive_answer(search_query, results)
            st.markdown(answer)

        cited = [c.tag for c in cited_sources(answer, results)]
        if sources:
            render_sources(sources, cited)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources, "cited": cited})
