"""
Command-line entry point for the hybrid RAG engine.

Usage:
    python cli.py                              # interactive mode
    python cli.py --query "середня вартість дронів у 2024 році"
"""

import argparse
import logging
import sys
from pathlib import Path

import chromadb

from prozorro import config
from prozorro.llm import client as llm_client
from prozorro.logging_setup import setup_logging
from prozorro.routing.router import answer_query
from prozorro.vector.embedder import Embedder

logger = logging.getLogger("prozorro.cli")


def interactive_loop(collection, embedder: Embedder, db_path: Path, llm_model: str, top_k: int):
    print("Prozorro Defense AI Explorer — hybrid RAG mode. Ctrl+C or 'exit' to quit.\n")
    while True:
        try:
            query = input("Питання> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in ("exit", "quit"):
            break
        print()
        print(answer_query(collection, embedder, db_path, llm_model, query, top_k))
        print()


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Hybrid SQL + vector RAG over Prozorro tenders.")
    parser.add_argument("--chroma-path", type=Path, default=config.CHROMA_PATH)
    parser.add_argument("--db-path", type=Path, default=config.DB_PATH, help="DuckDB file for the SQL routing path")
    parser.add_argument("--embed-model", default=config.EMBEDDING_MODEL, help="Must match the model used at load time")
    parser.add_argument("--llm-model", default=config.LLM_MODEL, help="Ollama model tag, e.g. qwen2.5:14b-instruct")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--query", type=str, default=None, help="Single query; omit for interactive mode")
    args = parser.parse_args()

    if not args.chroma_path.exists():
        logger.error("Chroma path %s does not exist — run `python -m prozorro.etl.load` first", args.chroma_path)
        sys.exit(1)

    if not args.db_path.exists():
        logger.error("DuckDB file %s does not exist — run `python -m prozorro.etl.transform` first", args.db_path)
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(args.chroma_path))
    try:
        collection = client.get_collection(config.COLLECTION_NAME)
    except Exception:
        logger.error("Collection '%s' not found at %s — run `python -m prozorro.etl.load` first",
                     config.COLLECTION_NAME, args.chroma_path)
        sys.exit(1)

    embedder = Embedder(args.embed_model)

    # Fail fast with a clear message if the configured LLM provider isn't
    # reachable, rather than a raw exception on the first query.
    try:
        llm_client.health_check()
    except Exception as e:
        logger.error(str(e))
        sys.exit(1)

    if args.query:
        print(answer_query(collection, embedder, args.db_path, args.llm_model, args.query, args.top_k))
    else:
        interactive_loop(collection, embedder, args.db_path, args.llm_model, args.top_k)


if __name__ == "__main__":
    main()
