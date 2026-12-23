"""TF-IDF + SQLite Knowledge Base Retrieval Module.

Indexes all curated resources stored in SQLite and retrieves relevant entries using:
- TF-IDF cosine similarity over resource text (title, summary, steps, domain, category)
- Support requirement alignment boost
- Context domain alignment boost
- Predicted emotion overlap boost
- Session/feedback adjustment (excludes or demotes previously unhelpful resource IDs)
"""

from typing import Dict, Any, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.database import list_resources
from app.preprocessing import clean_text


class KnowledgeRetrievalService:
    def __init__(self) -> None:
        self.resources: List[Dict[str, Any]] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        self.reload()

    def reload(self) -> None:
        self.resources = list_resources()
        if not self.resources:
            self.vectorizer = None
            self.matrix = None
            return
        corpus = []
        for r in self.resources:
            doc = " ".join([
                r["title"],
                r["category"].replace("_", " "),
                r["context_domain"].replace("_", " "),
                " ".join(r["emotions"]),
                r["summary"],
                " ".join(r["steps"]),
            ])
            corpus.append(clean_text(doc))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        requirement: Optional[str] = None,
        context_domain: Optional[str] = None,
        emotions: Optional[List[str]] = None,
        excluded_resource_ids: Optional[List[int]] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if not self.resources or self.vectorizer is None or self.matrix is None:
            self.reload()
        if not self.resources:
            return []

        cleaned_q = clean_text(query or "")
        if requirement:
            cleaned_q += " " + requirement.replace("_", " ")
        if context_domain:
            cleaned_q += " " + context_domain.replace("_", " ")
        q_vec = self.vectorizer.transform([cleaned_q])
        sims = cosine_similarity(q_vec, self.matrix)[0]

        excluded_ids = set(excluded_resource_ids or [])
        emo_set = set(emotions or [])

        scored = []
        for i, r in enumerate(self.resources):
            if r["id"] in excluded_ids:
                continue
            sim_score = float(sims[i])
            req_bonus = 0.34 if requirement and r["category"] == requirement else 0.0
            ctx_bonus = 0.30 if context_domain and r["context_domain"] == context_domain else (
                0.08 if r["context_domain"] == "general_emotional_difficulty" else 0.0
            )
            r_emos = set(r["emotions"])
            emo_overlap = len(emo_set & r_emos) / max(1, len(emo_set)) if emo_set else 0.0
            emo_bonus = 0.14 * emo_overlap
            total_score = 0.40 * sim_score + req_bonus + ctx_bonus + emo_bonus
            scored.append((total_score, sim_score, r))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for total, sim, r in scored[:top_k]:
            item = dict(r)
            item["relevance_score"] = round(float(min(1.0, total)), 3)
            item["tfidf_similarity"] = round(float(sim), 3)
            item["match_reasons"] = [
                reason for reason in (
                    f"Matches requirement: {r['category'].replace('_', ' ')}" if requirement and r["category"] == requirement else None,
                    f"Matches context: {r['context_domain'].replace('_', ' ')}" if context_domain and r["context_domain"] == context_domain else None,
                    "Emotion-aligned resource" if emo_set & set(r["emotions"]) else None,
                ) if reason
            ]
            results.append(item)
        return results
