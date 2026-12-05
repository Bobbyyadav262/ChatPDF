# 📄 ChatPDF

**Ask your PDFs a question. Get the answer, and the exact page it came from.**

Upload contracts, handbooks, manuals or reports, ask in plain English, and ChatPDF answers with a citation you can click through to check. If the answer isn't in your documents, it says so instead of making something up.

**[▶ Try the live demo](https://YOUR-APP.streamlit.app)**: no sign-up and no API key. A sample employee handbook is loaded so you can start asking straight away.

![ChatPDF answering a question with a page citation](docs/answer.png)

## Why it's different

- **Every answer shows its source.** Each claim carries a citation like `[S1]` linked to the document and page, with the original passage one click away.
- **It won't bluff.** Off-topic questions get "I couldn't find that in your documents", not a confident guess.
- **It follows the conversation.** Ask "How much annual leave do I get?", then "Can I carry them over?", and it knows what "them" means.
- **Use the AI you want, including free ones.** Claude, Google Gemini, Groq, OpenRouter, OpenAI, or a model running on your own computer with Ollama. Pick one in the sidebar and paste its key. With no key at all, the app quotes the most relevant sentences, so the demo costs nothing to run.
- **Its accuracy is measured, not assumed.** On its test set it puts the right page first **94%** of the time, and the right page is in the top three for **100%** of questions. **72 automated tests** guard that.

## How it works

```
Your PDFs ─► split into page-sized chunks ─► searched by keyword + meaning ─► best 5 passages
                                                                                   │
                         answer with page citations ◄─ your AI model (or free mode) ◄┘
```

1. **Read**: text is extracted page by page, so every passage remembers its page number.
2. **Search**: each question is matched by keywords *and* by meaning, the results are merged, and a second model re-ranks them for precision.
3. **Answer**: the AI model you picked writes a reply using only those passages and cites each one. Free mode quotes them directly.
4. **Show the proof**: citation badges and the retrieved passages appear under every answer.

**Built with:** Python · Streamlit · Claude, Gemini, Groq, OpenRouter, OpenAI or Ollama · BM25 · fastembed (local embeddings and reranker, CPU only) · pypdf · pytest · Docker

## Choose your AI provider

| Provider | Cost | Get a key |
|---|---|---|
| **Google Gemini** | Free tier with a Google account | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **Groq** | Free tier on some open models, very fast | [console.groq.com/keys](https://console.groq.com/keys) |
| **OpenRouter** | Models ending in `:free` cost nothing (daily limits) | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Ollama** | Free; runs on your computer, no key, works offline | [ollama.com/download](https://ollama.com/download), then `ollama pull llama3.2` |
| **Claude (Anthropic)** | Paid; best answer quality | [console.anthropic.com](https://console.anthropic.com/settings/keys) |
| **OpenAI** | Paid | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |

Once you enter a key, the model dropdown fills with the models that key can actually use, so it stays current as providers change their free tiers. You can also type any model id yourself. Keys stay in your browser session and are only ever sent to their own provider. Free tiers change often, so check the provider's page for current limits.

## Run it locally (2 minutes)

```bash
git clone https://github.com/Bobbyyadav262/ChatPDF.git
cd ChatPDF
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and ask a question about the sample handbook, or upload your own PDFs. For written answers at no cost, pick **Google Gemini** in the sidebar and paste a free key from [AI Studio](https://aistudio.google.com/apikey).

## Adapt it for your business

This repo is a working base for a document assistant. Common next steps:

| You need | Change |
|---|---|
| Your own documents: policies, contracts, manuals, research | Upload them. No code changes. |
| Thousands of documents | Swap the in-memory index for a vector database (pgvector, Qdrant, Pinecone, OpenSearch) |
| Scanned paper documents | Add OCR (Tesseract or AWS Textract) to `rag/pdf_loader.py` |
| A different or private AI model | Six providers are built in. Any OpenAI-compatible endpoint (Azure, vLLM, LM Studio, a company proxy) is one entry in `rag/llm.py`. Search doesn't depend on the model. |
| Logins, a chat history, or an API for your own app | Put a FastAPI service and a database around the `rag/` package |

## Under the hood

For engineers reviewing the code:

- **Page-exact citations.** Chunks (up to 900 characters, sentence-aligned, 150-character overlap) never cross a page boundary.
- **Hybrid retrieval.** BM25 and dense embeddings (`bge-small-en-v1.5`) are merged with Reciprocal Rank Fusion, then reordered by a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Relevance cut-off.** Weak semantic matches are dropped, so off-topic questions return nothing. The thresholds were calibrated on measured similarity scores.
- **Follow-ups.** The chosen model rewrites a follow-up into a standalone search query. In free mode, a heuristic adds the previous question.
- **Provider-agnostic.** `rag/llm.py` puts every provider behind one interface: Claude through the official Anthropic SDK, the rest through the OpenAI-compatible API. Models are listed live from each provider, and errors are translated into plain messages. Tests run the real `openai` SDK against a local fake server, so no keys are needed.
- **Hardened.** Prompt-injection escaping, friendly handling of damaged, password-protected and oversized PDFs, usage caps on the host's API key, bounded caches, and no secrets in the Docker image.
- **Graceful degradation.** If a model can't load, search keeps working with what's left. If the Claude API fails, the app falls back to free mode.

**Retrieval quality** (`python scripts/eval_retrieval.py`, 41 questions, top 3):

| Set-up | Right page first | Right page in top 3 | Off-topic correctly empty |
|---|---|---|---|
| Keyword only | 86% | 89% | 100% |
| Keyword + embeddings | 89% | 94% | 100% |
| **+ reranker (default)** | **94%** | **100%** | **100%** |

The sample is a six-page document, so these numbers are a regression check rather than a benchmark. Point the script at your own PDFs with `--pdf` and `--cases`.

**Tests:** `pip install -r requirements-dev.txt && pytest -q`

<details>
<summary><b>Project structure</b></summary>

| File | What it does |
|---|---|
| `app.py` | Streamlit interface: uploads, chat, citation badges, usage caps |
| `rag/pdf_loader.py` | Extracts and cleans text page by page; rejects bad files with a clear reason |
| `rag/chunker.py` | Sentence-aware chunks that stay within one page |
| `rag/retriever.py` | Hybrid search, relevance cut-off and reranking |
| `rag/query.py` | Follow-up detection and history clean-up |
| `rag/answer.py` | Prompts, streaming answers, follow-up rewriting, citations, free mode |
| `rag/llm.py` | The six AI providers behind one interface; live model lists; friendly errors |
| `rag/index.py` | Builds the search index and reports skipped files |
| `rag/evaluation.py` | Retrieval metrics |
| `rag/rate_limit.py` | Caps questions answered with the host's key |
| `scripts/eval_retrieval.py` | Compares search set-ups on a question set |
| `evals/` | Test questions with known answer pages |
| `tests/` | 72 tests, including headless tests of the full app |

</details>

## Deploy for free

**Streamlit Community Cloud:** push to GitHub, open [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick this repo and `app.py`, set Python to 3.12, and deploy.

**Hugging Face Spaces (Docker):** create a Docker Space, push the repo, and start this README with:

```yaml
---
title: ChatPDF
emoji: 📄
sdk: docker
app_port: 7860
---
```

Visitors can use their own API key, so hosting is free. To let the demo write answers without visitors entering a key, add a key as a secret. A free Gemini key is a good choice. Questions on your key are capped, and past the cap answers switch to free mode. Ollama only works where Ollama is running, so it's for local use, not a hosted demo.

| Setting (secret or environment variable) | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | none | Host key for that provider, used when a visitor doesn't enter their own |
| `OLLAMA_BASE_URL` (or `<PROVIDER>_BASE_URL`) | provider default | Point a provider at another address, such as a remote Ollama or a proxy |
| `OWNER_KEY_MAX_PER_SESSION` | `10` | Questions per visitor per 24 h on the host key |
| `OWNER_KEY_MAX_PER_HOUR` | `60` | Questions per hour across all visitors on the host key |
| `INDEX_CACHE_MAX_ENTRIES` | `8` | Document sets kept in memory |
| `INDEX_CACHE_TTL_SECONDS` | `3600` | How long an unused document set stays cached |

## Work with me

Need an assistant that answers questions from *your* documents, such as an HR policy bot, a contract reviewer or a support knowledge base? I build and deploy these end to end.

**[Get in touch](https://YOUR-WEBSITE)**

---

MIT licensed. The sample handbook in `sample_docs/` is fictional and generated by `scripts/make_sample_pdf.py`.
