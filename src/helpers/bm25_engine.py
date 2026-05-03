from rank_bm25 import BM25Okapi
import numpy as np

class BM25Engine:
    def __init__(self, documents):
        self.documents = documents
        # تقطيع النصوص (Tokenization)
        
        self.tokenized_corpus = [doc.split(" ") for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def get_top_results(self, query, top_k=5):
        tokenized_query = query.split(" ")
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(doc_scores)[::-1][:top_k]
        
        results = []
        for i in top_indices:
            if doc_scores[i] > 0:
                results.append({
                    "text": self.documents[i],
                    "score": float(doc_scores[i])
                })
        return results
    