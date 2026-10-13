import math
import re
from collections import Counter
from drugbank_data_300_backup import DRUGBANK_RECORDS

LOW_CONFIDENCE_THRESHOLD = 0.3
TOP_K                    = 3


def _tokenise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def _build_tfidf_index(corpus: list[dict]) -> dict:
    tokenised = [_tokenise(doc["text"]) for doc in corpus]
    N         = len(corpus)

    df: dict[str, int] = {}
    for tokens in tokenised:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    idf: dict[str, float] = {
        term: math.log((N + 1) / (cnt + 1)) + 1.0
        for term, cnt in df.items()
    }

    doc_vectors = []
    for tokens in tokenised:
        tf    = Counter(tokens)
        total = max(len(tokens), 1)
        vec   = {term: (cnt / total) * idf.get(term, 0.0)
                 for term, cnt in tf.items()}
        doc_vectors.append(vec)

    return {"doc_vectors": doc_vectors, "idf": idf, "corpus": corpus}


def _cosine_similarity(vec_a: dict[str, float],
                        vec_b: dict[str, float]) -> float:
    dot    = sum(vec_a.get(t, 0.0) * v for t, v in vec_b.items())
    norm_a = math.sqrt(sum(v * v for v in vec_a.values())) or 1e-10
    norm_b = math.sqrt(sum(v * v for v in vec_b.values())) or 1e-10
    return dot / (norm_a * norm_b)


def _query_vector(query_tokens: list[str],
                  idf: dict[str, float]) -> dict[str, float]:
    tf    = Counter(query_tokens)
    total = max(len(query_tokens), 1)
    return {term: (cnt / total) * idf.get(term, 0.0)
            for term, cnt in tf.items()
            if term in idf}


_CORPUS = [
    {"id": rec["id"], "text": rec["text_corpus"], "record": rec}
    for rec in DRUGBANK_RECORDS
]
_INDEX = _build_tfidf_index(_CORPUS)


class RAGResult:

    def __init__(self,
                 top_passages:   list[dict],
                 max_similarity: float,
                 query:          str):
        self.top_passages   = top_passages
        self.max_similarity = max_similarity
        self.query          = query
        self.low_confidence = max_similarity < LOW_CONFIDENCE_THRESHOLD

    @property
    def context_text(self) -> str:
        parts = []
        for i, p in enumerate(self.top_passages, 1):
            parts.append(
                f"[Passage {i} | similarity={p['similarity']:.3f}]\n{p['text']}"
            )
        return "\n\n".join(parts)

    @property
    def confidence_label(self) -> str:
        return "Low_Confidence" if self.low_confidence else "RAG_Supplemented"

    def to_dict(self) -> dict:
        return {
            "rag_source":       "RAG",
            "max_similarity":   round(self.max_similarity, 3),
            "low_confidence":   self.low_confidence,
            "confidence_label": self.confidence_label,
            "num_passages":     len(self.top_passages),
            "top_passage_ids":  [p["record"]["id"] for p in self.top_passages],
        }

    def __repr__(self):
        return (f"RAGResult(sim={self.max_similarity:.3f}, "
                f"label={self.confidence_label}, "
                f"ids={[p['record']['id'] for p in self.top_passages]})")


def rag_retrieve(drug_a: str, drug_b: str, k: int = TOP_K) -> RAGResult:
    query_tokens = _tokenise(f"{drug_a} {drug_b}")
    query_vec    = _query_vector(query_tokens, _INDEX["idf"])

    scored = [
        (_cosine_similarity(query_vec, doc_vec), idx)
        for idx, doc_vec in enumerate(_INDEX["doc_vectors"])
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    top_passages = []
    for sim, idx in scored[:k]:
        doc = _CORPUS[idx]
        top_passages.append({
            "text":       doc["text"],
            "similarity": sim,
            "record":     doc["record"],
        })

    max_sim = top_passages[0]["similarity"] if top_passages else 0.0
    return RAGResult(top_passages=top_passages, max_similarity=max_sim,
                     query=f"{drug_a} {drug_b}")


RAG_SYSTEM_PROMPT = (
    "You are a clinical pharmacist assistant evaluating a drug-drug interaction.\n"
    "You have been provided with retrieved passages from a medical knowledge base.\n"
    "Use the retrieved passages as supporting evidence, and supplement with your\n"
    "clinical pharmacology knowledge to make the best possible assessment.\n"
    "Be direct — make a clear YES or NO judgment based on all available evidence."
)

RAG_USER_TEMPLATE = """\
Retrieved knowledge base passages:
---
{context}
---

Using the retrieved passages above as evidence, together with your clinical knowledge, evaluate:
Drug A: {drug_a}
Drug B: {drug_b}

Respond using EXACTLY this format (no extra text):
INTERACTION_EXISTS: [YES / NO / UNKNOWN]
SEVERITY: [MAJOR / MODERATE / MINOR / NONE / UNKNOWN]
INTERACTION_TYPE: [PHARMACOKINETIC / PHARMACODYNAMIC / MIXED / UNKNOWN]
MECHANISM_TYPE: [CYP_METABOLISM / PROTEIN_BINDING / TRANSPORTER / PD_SYNERGISM / PD_ANTAGONISM / OTHER / UNKNOWN]
MECHANISM: [one-sentence explanation based on the passages]
CLINICAL_RECOMMENDATION: [what the clinician should do]"""


def build_rag_prompt(drug_a: str,
                     drug_b: str,
                     rag_result: RAGResult) -> tuple[str, str]:
    user_prompt = RAG_USER_TEMPLATE.format(
        context=rag_result.context_text,
        drug_a=drug_a,
        drug_b=drug_b,
    )
    return RAG_SYSTEM_PROMPT, user_prompt
