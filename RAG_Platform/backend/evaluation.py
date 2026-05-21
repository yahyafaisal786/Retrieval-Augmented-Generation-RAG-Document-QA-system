import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, util
# from backend.vector_store import get_vector_store
# from backend.config import get_settings
from vector_store import get_vector_store
from config import get_settings

class RAGEvaluator:
    def __init__(self):
        self.settings = get_settings()
        self.vector_store = get_vector_store()
        self.model = SentenceTransformer(self.settings.EMBEDDING_MODEL)

    def evaluate_retrieval(
        self, user_id: str, test_cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        metrics = {"context_precision": [], "context_recall": [], "mean_reciprocal_rank": []}
        for case in test_cases:
            q = case["question"]
            retrieved = self.vector_store.similarity_search(q, user_id, k=10)
            if not retrieved:
                continue

            q_emb = self.model.encode(q, convert_to_tensor=True)
            ret_embs = self.model.encode(
                [d.page_content for d in retrieved], convert_to_tensor=True
            )
            sims = util.cos_sim(q_emb, ret_embs)[0].cpu().numpy()

            top_k = min(5, len(retrieved))
            metrics["context_precision"].append(float(np.mean(sims[:top_k])))

            rr = 0.0
            rel_ids = set(case.get("relevant_doc_ids", []))
            if rel_ids:
                for rank, doc in enumerate(retrieved, 1):
                    if doc.metadata.get("document_id") in rel_ids:
                        rr = 1.0 / rank
                        break
            metrics["mean_reciprocal_rank"].append(rr)

            gt = case.get("ground_truth_contexts", [])
            if gt:
                gt_embs = self.model.encode(gt, convert_to_tensor=True)
                sim_matrix = util.cos_sim(gt_embs, ret_embs).cpu().numpy()
                recalled = np.sum(np.max(sim_matrix, axis=1) > 0.7)
                metrics["context_recall"].append(recalled / len(gt))

        result = {}
        for k, v in metrics.items():
            if v:
                result[k] = {
                    "mean": round(float(np.mean(v)), 3),
                    "std": round(float(np.std(v)), 3),
                    "count": len(v),
                }
            else:
                result[k] = {"mean": 0, "std": 0, "count": 0}
        return result

    def evaluate_answer(
        self, question: str, answer: str, contexts: List[str]
    ) -> Dict[str, float]:
        q_emb = self.model.encode(question, convert_to_tensor=True)
        a_emb = self.model.encode(answer, convert_to_tensor=True)
        relevance = float(util.cos_sim(q_emb, a_emb)[0][0])

        faithfulness = 0.0
        if contexts:
            c_embs = self.model.encode(contexts, convert_to_tensor=True)
            sims = util.cos_sim(a_emb, c_embs)[0].cpu().numpy()
            faithfulness = float(np.max(sims))

        return {
            "answer_relevance": round(relevance, 3),
            "faithfulness": round(faithfulness, 3),
        }