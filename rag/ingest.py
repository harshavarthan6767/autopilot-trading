import chromadb
import os
from loguru import logger

CHROMA_DIR = "artifacts/chromadb"
COLLECTION_NAME = "trade_journal"


def get_or_create_collection():
    """Get or create the persistent ChromaDB collection for trade history."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
        logger.debug(f"ChromaDB: loaded collection ({collection.count()} docs)")
    except ValueError:
        collection = client.create_collection(COLLECTION_NAME)
        logger.info("ChromaDB: created new collection")
    return collection


def ingest_trade_journal(journal_path: str = "logs/journal.csv"):
    """Read journal.csv and upsert entries into ChromaDB for RAG retrieval."""
    if not os.path.exists(journal_path):
        logger.warning(f"Trade journal not found: {journal_path}")
        return

    collection = get_or_create_collection()
    import pandas as pd

    try:
        df = pd.read_csv(journal_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return

    if df.empty:
        return

    ids = []
    documents = []
    metadatas = []

    for _, row in df.iterrows():
        doc_id = f"{row.get('ticker', 'UNKNOWN')}_{row.get('timestamp', '0')}"
        doc_text = (
            f"Trade: {row.get('action', 'HOLD')} {row.get('ticker', '?')} "
            f"| Score: {row.get('forecast_score', '?')} "
            f"| Sentiment: {row.get('sentiment', '?')} "
            f"| Notional: ${row.get('notional', 0)} "
            f"| Reason: {row.get('reasoning', '')}"
        )
        ids.append(doc_id)
        documents.append(doc_text)
        metadatas.append({
            "ticker": str(row.get("ticker", "")),
            "action": str(row.get("action", "")),
            "timestamp": str(row.get("timestamp", "")),
        })

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info(f"ChromaDB: ingested {len(ids)} trade entries")


def clear_collection():
    """Delete and recreate the collection."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass
    collection = client.create_collection(COLLECTION_NAME)
    logger.info("ChromaDB: collection cleared and recreated")
    return collection
