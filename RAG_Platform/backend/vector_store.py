import os
import uuid
from functools import lru_cache
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
# from backend.config import get_settings
from config import get_settings

class VectorStoreManager:
    def __init__(self):
        self.settings = get_settings()
        os.makedirs(self.settings.VECTOR_STORE_DIR, exist_ok=True)

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.client = chromadb.PersistentClient(
            path=self.settings.VECTOR_STORE_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def add_documents(self, documents: List[Document], user_id: str) -> None:
        if not documents:
            return
        texts = [d.page_content for d in documents]
        metadatas = []
        ids = []
        for i, d in enumerate(documents):
            meta = dict(d.metadata)
            meta["user_id"] = user_id
            for k, v in list(meta.items()):
                if v is None:
                    meta[k] = ""
                elif not isinstance(v, (str, int, float, bool)):
                    meta[k] = str(v)
            metadatas.append(meta)
            ids.append(f"{user_id}_{meta.get('document_id', 'unk')}_{i}_{uuid.uuid4().hex[:8]}")
        embeddings = self._embed(texts)
        self.collection.add(
            documents=texts, metadatas=metadatas, ids=ids, embeddings=embeddings
        )

    def similarity_search(self, query: str, user_id: str, k: int = 5) -> List[Document]:
        q_emb = self.embeddings.embed_query(query)
        results = self.collection.query(
            query_embeddings=[q_emb], n_results=k, where={"user_id": user_id}
        )
        docs = []
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            content = results["documents"][0][i]
            docs.append(Document(page_content=content, metadata=meta))
        return docs

    def delete_user_documents(self, user_id: str) -> None:
        try:
            self.collection.delete(where={"user_id": user_id})
        except Exception:
            pass

    def delete_document(self, user_id: str, document_id: str) -> None:
        try:
            res = self.collection.get(where={"user_id": user_id})
            to_delete = []
            for i, meta in enumerate(res.get("metadatas", [])):
                if meta and meta.get("document_id") == document_id:
                    to_delete.append(res["ids"][i])
            if to_delete:
                self.collection.delete(ids=to_delete)
        except Exception as e:
            print(f"Delete error: {e}")

    def get_user_documents(self, user_id: str) -> List[Dict[str, Any]]:
        try:
            res = self.collection.get(where={"user_id": user_id})
        except Exception:
            return []
        from collections import defaultdict
        chunk_counts = defaultdict(int)
        info_map = {}
        for meta in res.get("metadatas", []):
            if not meta:
                continue
            did = meta.get("document_id")
            if did:
                chunk_counts[did] += 1
                if did not in info_map:
                    info_map[did] = {
                        "source": meta.get("source", "unknown"),
                        "extension": meta.get("extension"),
                    }
        return [
            {
                "document_id": did,
                "source": info["source"],
                "extension": info["extension"],
                "chunk_count": chunk_counts[did],
            }
            for did, info in info_map.items()
        ]

@lru_cache()
def get_vector_store():
    return VectorStoreManager()