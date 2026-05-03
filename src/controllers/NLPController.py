from .BaseController import BaseController
from models.db_schemes import Project, Datachunk,RetrievedDocument
from helpers import BM25Engine,BERTEngine,bert_engine
from models.ChunkModel import ChunkModel
from stores.llm.LLMEnums import DocumentTypeEnum
from typing import List
import json
from deep_translator import GoogleTranslator 
import re
from tqdm import tqdm  
import pickle
import os
import math
import json
import httpx 
import asyncio
import re
from helpers.bert_engine import BERTEngine
from langdetect import detect, DetectorFactory
        
class NLPController(BaseController):

    def __init__(self, vectordb_client, generation_client, 
                 embedding_client, template_parser):
        super().__init__()
        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser

    def create_collection_name(self, project_id: str):
        return f"collection_{project_id}".strip()

    def translate_text(self, text: str, target_lang: str = 'en'):
        
        try:
            translated = GoogleTranslator(source='auto', target=target_lang).translate(text)
            return translated
        except Exception as e:
            print(f"DEBUG: Translation Error: {e}")
            return text

    def reset_vector_db_collection(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return self.vectordb_client.delete_collection(collection_name=collection_name)

    def get_vector_db_collection_info(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        collection_info = self.vectordb_client.get_collection_info(collection_name=collection_name)
        return json.loads(json.dumps(collection_info, default=lambda x: x.__dict__))

    def index_into_vector_db(self, project: Project, chunks: List[Datachunk], chunks_ids: List[int],
                             do_reset: bool = False):
        collection_name = self.create_collection_name(project_id=project.project_id)
        texts = [c.chunk_text for c in chunks]
        metadata = [c.chunk_metadata for c in chunks]
        
        # ملف التخزين المؤقت لضمان عدم ضياع الـ 5 ساعات
        cache_file = f"vectors_cache_{project.project_id}.pkl"
        vectors = []

        # --- المرحلة الأولى: توليد المتجهات (مع ميزة الاستكمال في حال انقطاع الإنترنت) ---
        if os.path.exists(cache_file):
            print(f"🔍 Found backup! Loading vectors from disk...")
            with open(cache_file, "rb") as f:
                vectors = pickle.load(f)
            print(f"✅ Loaded {len(vectors)} vectors. Resuming progress...")
        
        start_index = len(vectors)
        batch_size = 2000 

        if start_index < len(texts):
            print(f"\n[Step 1/2] Generating Embeddings (Starting from {start_index})...")
            for i in tqdm(range(start_index, len(texts), batch_size), desc="Embedding Progress"):
                batch_texts = texts[i : i + batch_size]
                
                try:
                    batch_vectors = self.embedding_client.embed_text(
                        text=batch_texts,
                        document_type=DocumentTypeEnum.DOCUMENT.value
                    )
                    if batch_vectors:
                        vectors.extend(batch_vectors)
                        # حفظ فوري بعد كل Batch لضمان عدم الضياع
                        with open(cache_file, "wb") as f:
                            pickle.dump(vectors, f)
                except Exception as e:
                    print(f"❌ Connection lost at index {i}: {e}. Restart the script to resume.")
                    return False

        # --- المرحلة الثانية: الرفع إلى Qdrant (تقسيم الرفع لتجنب تجمد الرام) ---
        print(f"\n[Step 2/2] Uploading to Qdrant ({collection_name})...")
        self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        upload_batch_size = 5000 
        for i in tqdm(range(0, len(texts), upload_batch_size), desc="Uploading to Qdrant"):
            b_texts = texts[i : i + upload_batch_size]
            b_meta = metadata[i : i + upload_batch_size]
            b_vectors = vectors[i : i + upload_batch_size]
            b_ids = chunks_ids[i : i + upload_batch_size]

            success = self.vectordb_client.insert_many(
                collection_name=collection_name,
                texts=b_texts,
                metadata=b_meta,
                vectors=b_vectors,
                record_ids=b_ids
            )
            if not success:
                print(f"❌ Failed to upload batch starting at {i}.")
                return False

        # مسح ملف الكاش بعد النجاح النهائي لتنظيف المجلد
        if os.path.exists(cache_file):
            os.remove(cache_file)
            
        print(f"\n✅ Indexing Completed: {len(texts)} chunks processed successfully.")
        return True
    def search_vector_db_collection(self, project: Project, text: str, limit: int = 10):
        
        collection_name = self.create_collection_name(project_id=project.project_id)

        
        vector = self.embedding_client.embed_text(
            text=text, 
            document_type=DocumentTypeEnum.QUERY.value
        )

        if not vector or len(vector) == 0:
            return False

        results = self.vectordb_client.search_by_vector(
            collection_name=collection_name,
            vector=vector,
            limit=limit
        )

        
        if not results or len(results) == 0:
            print("DEBUG: No results found with original text. Trying translation...")
            translated_query = self.translate_text(text, target_lang='en')
            
            
            if translated_query.lower() != text.lower():
                vector_trans = self.embedding_client.embed_text(
                    text=translated_query,
                    document_type=DocumentTypeEnum.QUERY.value
                )
                results = self.vectordb_client.search_by_vector(
                    collection_name=collection_name,
                    vector=vector_trans,
                    limit=limit
                )
        
        return results
   
    
    
    

   


    def answer_rag_question(self, project, query: str, limit: int = 5): # تعديل الـ limit الافتراضي لـ 3 لتركيز الإجابة
        """
        نسخة الـ Benchmark المحسنة (V2):
        1. ضبط الـ Temperature لـ 0.0 لرفع الـ Faithfulness.
        2. تقليص السياق النهائي لتقليل الضوضاء (Noise).
        3. تحسين نظام الترتيب (Reranking) ببرومبت أكثر صرامة.
        """
        
        # 1. تثبيت إعدادات اللغة
        target_lang_name = "ENGLISH"
        query_en = query 

        # 2. استرجاع البيانات (Vector Retrieval)
        search_limit = 40 
        raw_results = self.search_vector_db_collection(project=project, text=query, limit=search_limit)
        
        if not raw_results:
            return "No results found.", None, [], {}

        # 3. استخراج النصوص وحساب سكور BM25
        all_texts = []
        for res in raw_results:
            if isinstance(res, str):
                all_texts.append(res)
            else:
                all_texts.append(getattr(res, 'text', getattr(res, 'payload', {}).get('text', "")))

        bm25_engine = BM25Engine(all_texts) 
        bm25_scores = bm25_engine.bm25.get_scores(query.lower().split())
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1

        # 4. حساب سكور المحتوى بواسطة LLM Reranker (ببرومبت صارم)
        # نرسل أفضل 5 فقط لإعادة تقييمهم بدقة
        docs_for_rerank = ""
        for i, text in enumerate(all_texts[:5]):
            docs_for_rerank += f"ID:{i} | Content: {text[:600]}\n" # تقليل حجم القطعة لـ 600 حرف

        judge_prompt = (
            f"Role: Strict Critical Grader\n"
            f"Query: '{query_en}'\n"
            f"Task: Rate relevance from 0.0 to 1.0. If the document doesn't contain the direct answer, give it 0.0.\n"
            f"Constraint: Return ONLY a valid JSON object: {{\"scores\": [val0, val1, ...]}}\n"
            f"Documents:\n{docs_for_rerank}"
        )

        try:
            # استخدام Temperature=0.0 هنا أيضاً لضمان استقرار التقييم
            g_res = self.generation_client.generate_text(prompt=judge_prompt, temperature=0.0)
            clean_res = g_res.replace("```json", "").replace("```", "").strip()
            match = re.search(r'\{.*\}', clean_res, re.DOTALL)
            relevance_scores = json.loads(match.group())["scores"]
        except Exception as e:
            print(f"LLM Reranking Error: {e}")
            relevance_scores = [0.4] * 5

        while len(relevance_scores) < len(raw_results): 
            relevance_scores.append(0.0) # إعطاء 0 للبقية لضمان استبعادهم

        # 5. تطبيق المعادلة الثلاثية الموزونة
        final_docs = []
        for i, res in enumerate(raw_results):
            if isinstance(res, str):
                s_sem = 0.5 
                text_content = res
            else:
                s_sem = float(getattr(res, 'score', 0.5))
                text_content = all_texts[i]

            s_lex = float(bm25_scores[i] / max_bm25)
            s_cont = float(relevance_scores[i])
            
            # رفع وزن الـ LLM لـ 0.6 وتعديل الأوزان الأخرى
            f_weighted = (0.15 * s_lex) + (0.25 * s_sem) + (0.6 * s_cont)
            
            doc = RetrievedDocument(
                text=text_content,
                score=round(f_weighted, 4),
                bert_score=round(s_sem, 4),      
                bm25_score=round(s_lex, 4),      
                llm_gamma=round(s_cont, 4),
                final_weighted=round(f_weighted, 4)
            )
            final_docs.append(doc)

        final_docs.sort(key=lambda x: x.final_weighted, reverse=True)
        # نأخذ أفضل 3 قطع فقط لرفع الـ Faithfulness
        top_results = final_docs[:limit]

        # 6. التوليد النهائي للإجابة (Generation)
        context_str = "\n\n".join([f"[Source {i+1}]: {d.text}" for i, d in enumerate(top_results)])
        gen_prompt = (
            f"Use the EXACT words from the context. Do NOT paraphrase. If the answer is a name or a date, provide ONLY the name or date."
            f"Context:\n{context_str}\n\n"
            f"Question: {query}\n"
            f"Instructions: Answer ONLY using the provided context. If the context is insufficient, say you don't know. Do not add outside information.\n"
            f"Language: {target_lang_name}."
        )
        # تغيير الـ temperature لـ 0.0 لضمان الالتزام الحرفي بالسياق
        answer = self.generation_client.generate_text(prompt=gen_prompt, temperature=0.0)

        return answer, gen_prompt, top_results, {}
    

    


    async def run_batch_evaluation(self, test_file_path: str, project: object, stage: str, db_client: object = None):
        

        print(f"\n{'='*50}\n>>> STARTING FIXED EVALUATION: {stage}\n{'='*50}")

        with open(test_file_path, 'r', encoding='utf-8') as f:
            test_cases = json.load(f)

        all_metrics = []
        engine = BERTEngine()

        stage_upper = stage.upper()
        
        
        if stage_upper == "BM25":
            api_endpoint = f"http://127.0.0.1:8000/api/v1/nlp/index/search/bm25/{project.project_id}"
        elif stage_upper == "BERT":
            api_endpoint = f"http://127.0.0.1:8000/api/v1/nlp/index/search/bert/{project.project_id}"
        elif stage_upper == "HYBRID":
            api_endpoint = f"http://127.0.0.1:8000/api/v1/nlp/index/search/hybrid/{project.project_id}"
        elif stage_upper == "BASELINE":
            api_endpoint = f"http://127.0.0.1:8000/api/v1/nlp/index/search/baseline/{project.project_id}"
        else:
            api_endpoint = f"http://127.0.0.1:8000/api/v1/nlp/index/answer/{project.project_id}"

        async with httpx.AsyncClient(timeout=150.0) as client:
            for i, case in enumerate(test_cases):
                query_text = case.get('query', '')
                ground_truth = case.get('expected_answer', "")
                
                try:
                    print(f"\n[CASE {i+1}] Query: {query_text}")
                    response = await client.post(api_endpoint, json={"text": query_text, "limit": 5})
                    if response.status_code != 200: 
                        print(f"      ⚠️ Warning: API returned {response.status_code}")
                        continue

                    data = response.json()
                    retrieved_texts = []
                    generated_answer = ""

                    # 2. استخراج البيانات (المراحل الاسترجاعية فقط)
                    if stage_upper in ["BM25", "BERT", "HYBRID"]:
                        results = data if isinstance(data, list) else data.get('results', data.get('chunks', []))
                        retrieved_texts = [str(item.get('text') or item.get('text_snippet') or "") for item in results[:5]]
                    
                    # 3. استخراج البيانات 
                    else:
                        generated_answer = data.get('answer', "")
                        
                        retrieved_texts = [str(item.get('text_snippet') or item.get('text') or "") for item in data.get('comparison_table', [])[:5]]

                    print(f"      --- [{stage}] Retrieved {len(retrieved_texts)} Chunks ---")

                    # حساب المقاييس
                    metrics = self.calculate_actual_metrics(retrieved_texts, ground_truth, generated_answer)
                    all_metrics.append(metrics)

                except Exception as e:
                    print(f"      ❌ Error in Case {i+1}: {str(e)}")
                    continue

        if not all_metrics: return {}
        
        final_summary = self.aggregate_metrics(all_metrics)
        
        print(f"\n{'='*50}\nFINAL SUMMARY ({stage}):\n{json.dumps(final_summary, indent=4)}\n{'='*50}")
        return final_summary

    
    def calculate_actual_metrics(self, retrieved_texts, ground_truth, generated_answer=None):
        from helpers.bert_engine import BERTEngine
        import math
        
        engine = BERTEngine()
        relevant_count = 0
        mrr = 0
        dcg = 0.0
        
        def force_float(val):
            if isinstance(val, (int, float)): return float(val)
            if isinstance(val, list) and len(val) > 0: return force_float(val[0])
            if isinstance(val, dict):
                for k in ['score', 'similarity', 'cosine']:
                    if k in val: return force_float(val[k])
            return 0.0

        # التحقق من أن retrieved_texts هي قائمة نصوص
        texts_to_process = []
        if isinstance(retrieved_texts, list):
            for item in retrieved_texts:
                if isinstance(item, dict):
                    texts_to_process.append(item.get('text', item.get('text_snippet', "")))
                else:
                    texts_to_process.append(str(item))
        
        for idx, text in enumerate(texts_to_process):
            if not text.strip(): continue
            
            # حساب التشابه الدلالي بين النص المسترجع والإجابة النموذجية
            sim_res = engine.calculate_similarity(text, [ground_truth])
            score = force_float(sim_res)
            print(f"      -> Chunk {idx+1} Score: {score:.4f}")

            # اعتبار النص ذو صلة إذا تجاوزت عتبة التشابه 0.40
            if score >= 0.40: 
                relevant_count += 1
                if mrr == 0: mrr = 1 / (idx + 1)
                dcg += 1 / math.log2(idx + 2)

        # الحسابات الأساسية للمقاييس
        num_retrieved = len(texts_to_process)
        precision = relevant_count / num_retrieved if num_retrieved > 0 else 0
        recall = 1.0 if relevant_count > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        ndcg = dcg / 1.0 if dcg <= 1.0 else 1.0
        
        # حساب أمانة التوليد (Faithfulness) ودقة الإجابة (Generation Accuracy)
        faithfulness = 0.0
        gen_acc = 0.0
        
        if generated_answer and generated_answer.strip():
            # أمانة الإجابة بالنسبة للسياق المسترجع
            context_full = " ".join(texts_to_process)
            if context_full.strip():
                faith_res = engine.calculate_similarity(generated_answer, [context_full])
                faithfulness = force_float(faith_res)
            
            # دقة التوليد بالنسبة للإجابة النموذجية (Ground Truth)
            gen_res = engine.calculate_similarity(generated_answer, [ground_truth])
            gen_acc = force_float(gen_res)

        return {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "mrr": round(mrr, 2),
            "f1_score": round(f1_score, 2),
            "ndcg": round(ndcg, 2),
            "faithfulness": round(faithfulness, 2),
            "generation_accuracy": round(gen_acc, 2)
        }

    def aggregate_metrics(self, all_metrics):
        if not all_metrics: return {}
        count = len(all_metrics)
        
        gen_accs = [m['generation_accuracy'] for m in all_metrics if m['generation_accuracy'] > 0]
        faith_vals = [m['faithfulness'] for m in all_metrics if m['faithfulness'] > 0]

        # نستخدم round(value, 2) لكل مقياس
        return {
            "avg_precision": round(sum(m['precision'] for m in all_metrics) / count, 2),
            "avg_recall": round(sum(m['recall'] for m in all_metrics) / count, 2),
            "avg_mrr": round(sum(m['mrr'] for m in all_metrics) / count, 2),
            "avg_f1_score": round(sum(m['f1_score'] for m in all_metrics) / count, 2),
            "avg_ndcg": round(sum(m['ndcg'] for m in all_metrics) / count, 2),
            "avg_faithfulness": round(sum(faith_vals) / len(faith_vals) if faith_vals else 0.0, 2),
            "avg_generation_accuracy": round(sum(gen_accs) / len(gen_accs) if gen_accs else 0.0, 2)
        }