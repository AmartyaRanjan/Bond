# BOND

A RAG extension for [Draco](https://github.com/AmartyaRanjan/Draco), usable on its own or with LangChain and LangGraph.

**BOND adds only RAG capability.** Execution (budgets, deadlines, retries, tracing, policy, routing, handoffs, LLM providers,
graph running) stays in Draco / LangGraph / LangChain and is not duplicated here.

| BOND provides | Where |
|---|---|
| Similarity (cosine, dot, euclidean); HNSW, exact flat and BM25 indexes | `bond.similarity`, `bond.stores`, `bond.lexical` |
| Vector stores: memory, SQLite, Qdrant, OpenSearch, Postgres/pgvector | `bond.stores.create_store` |
| Retrieval: vector / lexical / hybrid (RRF, weighted), MMR, rerankers | `bond.Retriever` |
| Chunking + ingestion | `bond.split_text`, `bond.ingest` |
| Query rewriting, evidence evaluation, cited synthesis | `bond.QueryRewriter`, `EvidenceEvaluator`, `Synthesizer` |
| Embedders (local sentence-transformers, OpenAI-compatible, Gemini) | `bond.create_embedder` |
| Web search (Tavily, SearXNG) returning the same `Evidence` type | `bond.web` |

Adapters (`bond.adapters.*`):

- **draco**: `DracoLLM` (a Draco `ModelProvider` as BOND's LLM, so calls are budgeted/retried/traced by Draco), `DracoEmbedder`,
  `DracoRetriever` (plugs into Draco's `retrieval_workload`), `register_tools` (`knowledge_search`, `web_search`).
- **langgraph**: `rag_nodes` (retrieve/evaluate/rewrite/web/synthesize as node functions) and `should_continue`. You build the graph.
- **langchain**: `BondRetriever`, `as_tools`, `LangChainLLM`, `LangChainEmbedder`.

```bash
pip install -e ".[dev,qdrant,web,langgraph,draco,local]"
pytest                                          # offline tests
docker compose up -d && pytest -m integration   # Qdrant / OpenSearch / Postgres (not yet verified)
```

Status: alpha. OpenSearch and Postgres backends have not been run against live servers.
