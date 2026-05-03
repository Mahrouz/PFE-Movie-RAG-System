from sentence_transformers import SentenceTransformer, util

class BERTEngine:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        
        self.model = SentenceTransformer(model_name)

    def calculate_similarity(self, query, documents):
        # 1. تحويل السؤال والنصوص إلى أرقام (Embeddings)
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        doc_embeddings = self.model.encode(documents, convert_to_tensor=True)

        # 2. حساب الـ Score باستخدام Cosine Similarity (المعادلة الرياضية)
        cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0]

        results = []
        for i, score in enumerate(cosine_scores):
            results.append({
                "text": documents[i],
                "score": float(score) # النتيجة دائماً بين 0 و 1
            })
        
        # ترتيب النتائج حسب الأعلى سكور
        return sorted(results, key=lambda x: x['score'], reverse=True)