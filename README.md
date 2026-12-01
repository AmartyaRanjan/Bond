# BOND

Framework-neutral RAG building blocks, with adapters for LangChain, LangGraph and [Draco](https://github.com/AmartyaRanjan/Draco).

- **Similarity:** cosine, dot, euclidean
- **Indexes:** HNSW (pure numpy), exact flat, BM25 lexical
- **Retrieval:** vector / lexical / hybrid (RRF or weighted), MMR, rerankers
- **RAG steps:** query rewriting, evidence evaluation, cited synthesis, bounded pipeline with failure notes
- **Stores:** memory, SQLite, Qdrant, OpenSearch, Postgres (pgvector)
- **Providers:** `create_llm("anthropic:...")` / `openai:` / `google:` / `huggingface:` / `ollama:` / `vllm:` / any OpenAI-compatible URL; `create_embedder("local:...")`
- **Web search:** Tavily, SearXNG
- **Adapters:** `bond.adapters.langchain`, `bond.adapters.langgraph`, `bond.adapters.draco`

```bash
pip install -e ".[dev,qdrant,web,langgraph,draco]"
pytest                       # offline tests
docker compose up -d && pytest -m integration   # Qdrant / OpenSearch / Postgres (not yet verified)
```

Status: alpha. OpenSearch and Postgres backends have not yet been run against live servers.
