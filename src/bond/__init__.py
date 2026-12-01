"""BOND: framework-neutral RAG building blocks. Adapters live in `bond.adapters.*` (LangChain, LangGraph, Draco)."""
from bond.protocols import LLM, Embedder, VectorStore, WebSearch
from bond.providers import create_embedder, create_llm
from bond.rag.evaluate import EvidenceEvaluator
from bond.rag.pipeline import RAGPipeline
from bond.chunking import ingest, make_chunks, split_text
from bond.lexical import BM25Index
from bond.rag.rerank import CrossEncoderReranker, LexicalReranker, Reranker
from bond.rag.retrieve import Retriever, mmr, rrf, weighted_fusion
from bond.similarity import cosine, dot, euclidean
from bond.rag.rewrite import QueryRewriter
from bond.rag.synthesize import Synthesizer
from bond.stores import FlatIndex, HNSWIndex, MemoryStore, SQLiteStore, create_store
from bond.types import Answer, Assessment, Chunk, Citation, Evidence

__version__ = "0.1.0"
__all__ = ["LLM", "Embedder", "VectorStore", "WebSearch", "EvidenceEvaluator", "RAGPipeline", "Retriever", "rrf", "weighted_fusion", "mmr", "BM25Index", "FlatIndex", "Reranker", "LexicalReranker",
           "CrossEncoderReranker", "ingest", "make_chunks", "split_text", "cosine", "dot", "euclidean",
           "QueryRewriter", "Synthesizer", "HNSWIndex", "MemoryStore", "SQLiteStore", "create_store",
           "create_llm", "create_embedder", "Answer", "Assessment", "Chunk", "Citation", "Evidence"]
