from fastapi import FastAPI, APIRouter, status, Request, Depends
from helpers.config import get_settings, Settings
from fastapi.responses import JSONResponse
from routes.schemes.nlp import PushRequest, SearchRequest
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from controllers import NLPController
from models import ResponseSignal
from stores.llm.providers import OllamaProvider,OpenAIRouterProvider
from helpers import BM25Engine,BERTEngine,bert_engine
import logging
import codecs

logger = logging.getLogger('uvicorn.error')

nlp_router = APIRouter(
    prefix="/api/v1/nlp",
    tags=["api_v1", "nlp"],
)
@nlp_router.post("/index/push/{project_id}")
async def index_project(request: Request, project_id: str, push_request: PushRequest):

    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    chunk_model = await ChunkModel.create_instance(db_client=request.app.db_client)

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value}
        )
    
    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=OpenAIRouterProvider(),
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )


    all_chunks = await chunk_model.get_project_chunks(
        project_id=project.project_id, 
        page_size=None 
    )

    if not all_chunks:
        return JSONResponse(
            content={
                "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
                "inserted_items_count": 0,
                "message": "No chunks found to index."
            }
        )


    chunks_ids = list(range(len(all_chunks)))
    
 
    is_inserted = nlp_controller.index_into_vector_db(
        project=project,
        chunks=all_chunks,
        do_reset=push_request.do_reset,
        chunks_ids=chunks_ids
    )

    if not is_inserted:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value}
        )
        
    return JSONResponse(
        content={
            "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
            "inserted_items_count": len(all_chunks)
        }
    )

@nlp_router.post("/index/search/bm25/{project_id}")
async def search_bm25(request: Request, project_id: str, search_request: SearchRequest):
    # 1. جلب الكائنات اللازمة للتعامل مع قاعدة البيانات
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    chunk_model = await ChunkModel.create_instance(db_client=request.app.db_client)

    # 2. التأكد من وجود المشروع
    project = await project_model.get_project_or_create_one(project_id=project_id)
    if not project:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"signal": "PROJECT_NOT_FOUND"}
        )

    # 3. جلب كل النصوص (Chunks) الخاصة بهذا المشروع من MongoDB
    all_chunks = await chunk_model.get_project_chunks(project_id=project.project_id)
    
    if not all_chunks:
        return JSONResponse(content={"results": [], "message": "No data found for this project"})

    # 4. استخراج النصوص فقط من الكائنات
    texts = [chunk.chunk_text for chunk in all_chunks]

    # 5. تشغيل محرك BM25 (المعادلة الرياضية)
    bm25_engine = BM25Engine(texts)
    query_text = search_request.text
    limit = search_request.limit if search_request.limit else 5
    
    results = bm25_engine.get_top_results(query_text, top_k=limit)

    # 6. إعادة النتائج لـ Postman
    return JSONResponse(
        content={
            "signal": "BM25_SEARCH_SUCCESS",
            "method": "BM25 (Lexical Search)",
            "results": results
        }
    )

@nlp_router.post("/index/search/bert/{project_id}")
async def search_bert(request: Request, project_id: str, search_request: SearchRequest):
    # 1. كشف اللغة والترجمة (لتوحيد مدخلات البحث الدلالي)
    query = search_request.text
    try:
        translator = GoogleTranslator(source='auto', target='en')
        query_en = translator.translate(query)
    except:
        query_en = query

    # 2. استرجاع البيانات الدلالية (BERT via Vector DB)
    # نتبع نفس أسلوب دالة answer_rag_question بالبحث المزدوج
    search_limit = search_request.limit or 5
    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=OpenAIRouterProvider(),
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )
    # البحث بالنص الأصلي (Original) والنص المترجم (English)
    # إنشاء كائن يحتوي على خاصية project_id بسرعة
    project_obj = type('obj', (object,), {'project_id': project_id})

    # الاستدعاء الآن سيتم بنجاح لأن الدالة ستجد ما تبحث عنه
    results_original = nlp_controller.search_vector_db_collection(
        project=project_obj, 
        text=query, 
        limit=search_limit
    )

    results_en = nlp_controller.search_vector_db_collection(
        project=project_obj, 
        text=query_en, 
        limit=search_limit
    )    # 3. دمج النتائج وإزالة التكرار (Deduplication)
    seen_ids = set()
    final_results = []
    
    # ندمج القائمتين (results_original + results_en)
    for res in (results_original + results_en):
        res_id = getattr(res, 'id', id(res))
        if res_id not in seen_ids:
            final_results.append({
                "text": getattr(res, 'text', ""),
                "score": round(float(getattr(res, 'score', 0.0)), 4),
                "id": res_id
            })
            seen_ids.add(res_id)

    # 4. الترتيب حسب السكور الأعلى بعد الدمج
    final_results.sort(key=lambda x: x['score'], reverse=True)

    return JSONResponse(content={
        "signal": "BERT_SEARCH_SUCCESS",
        "method": "Vector-based Semantic Search",
        "results": final_results[:search_limit]
    })


    
@nlp_router.post("/index/search/hybrid/{project_id}")
async def search_hybrid(request: Request, project_id: str, search_request: SearchRequest):
    # 1. إعداد الكائن الوهمي والبيانات الأساسية
    # نستخدم نفس الفكرة لتجنب تعديل الدوال الأصلية
    project_obj = type('obj', (object,), {'project_id': project_id})
    query = search_request.text
    limit = search_request.limit or 10
    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=OpenAIRouterProvider(),
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )

    # 2. جلب نتائج BERT من الـ Vector DB (بدلاً من الحساب اليدوي)
    # نستخدم الدالة التي تبحث في الفهرس مباشرة
    results_vector = nlp_controller.search_vector_db_collection(
        project=project_obj, 
        text=query, 
        limit=20  # نأخذ عينة أكبر قليلاً للدمج
    )

    if not results_vector:
        return JSONResponse(status_code=404, content={"message": "No results found in Vector DB"})

    # استخراج النصوص والسكورات من نتائج BERT
    texts = [getattr(res, 'text', "") for res in results_vector]
    bert_scores = {getattr(res, 'text', ""): float(getattr(res, 'score', 0.0)) for res in results_vector}

    # 3. جلب نتائج BM25 (فقط للنصوص المسترجعة من BERT لضمان السرعة)
    bm25_engine = BM25Engine(texts)
    bm25_scores = bm25_engine.bm25.get_scores(query.lower().split())
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1

    # 4. عملية الدمج (Hybrid Logic)
    hybrid_results = []
    alpha = 0.7  # وزن BERT
    beta = 0.3   # وزن BM25

    for i in range(len(texts)):
        current_text = texts[i]
        s_sem = bert_scores.get(current_text, 0.0)
        s_lex = bm25_scores[i] / max_bm25
        
        # حساب السكور الهجين
        final_score = (alpha * s_sem) + (beta * s_lex)
        
        hybrid_results.append({
            "text": current_text,
            "score": round(final_score, 4),
            "details": {
                "bert": round(s_sem, 4), 
                "bm25_norm": round(s_lex, 4)
            }
        })

    # ترتيب النتائج النهائية
    hybrid_results.sort(key=lambda x: x['score'], reverse=True)

    return JSONResponse(content={
        "signal": "HYBRID_SEARCH_SUCCESS",
        "method": "Vector-based Hybrid Search",
        "results": hybrid_results[:limit]
    })


@nlp_router.post("/index/search/{project_id}")
async def search_index(request: Request, project_id: str, search_request: SearchRequest,
                            app_settings: Settings = Depends(get_settings)):
        
        query_text = search_request.text 
        limit = search_request.limit if search_request.limit else 5

        project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
        project = await project_model.get_project_or_create_one(project_id=project_id)

        if not project:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value}
            )

        nlp_controller = NLPController(
            vectordb_client=request.app.vectordb_client,
            generation_client=OpenAIRouterProvider(),
            embedding_client=request.app.embedding_client,
            template_parser=request.app.template_parser
        )

        # استدعاء الدالة التي تدمج (BERT + BM25 + Gamma) وترتب النتائج
        # نستخدم الدالة answer_rag_question ولكننا سنهتم فقط بالـ top_5 المسترجعة منها
        _, _, top_ranked_results,_ = nlp_controller.answer_rag_question(
            project=project,
            query=query_text,
            limit=limit
        )

        if not top_ranked_results:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value}
            )

        # إرجاع النتائج مرتبة مع كامل تفاصيل السكورات للمرحلة الرابعة
        cleaned_results = []
        for res in top_ranked_results:
            cleaned_results.append({
                "text": res.text,
                "final_score": round(float(res.score), 4),
                "details": {
                    "bert_score": round(float(res.bert_score), 4),
                    "bm25_score": round(float(res.bm25_score), 4),
                    "llm_gamma": round(float(res.llm_gamma), 4)
                }
            })

        return JSONResponse(
            content={
                "signal": ResponseSignal.VECTORDB_SEARCH_SUCCESS.value,
                "total_results": len(cleaned_results),
                "results": cleaned_results
            }
        )
        

@nlp_router.post("/index/answer/{project_id}")
async def answer_index(request: Request, project_id: str, search_request: SearchRequest,
                       app_settings: Settings = Depends(get_settings)):
    
    query_text = search_request.text
    
    # 1. جلب المشروع وإعداد المتحكم (نفس كودك السابق)
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)
    
    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=OpenAIRouterProvider(), 
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser
    )

    # 2. استدعاء الـ RAG
    answer, full_prompt, reranked_docs, metrics = nlp_controller.answer_rag_question(
        project=project, 
        query=query_text, 
        limit=10
    )

    

    comparison_data = []
    if reranked_docs:
        for doc in reranked_docs:
            comparison_data.append({
                "text_snippet": doc.text[:150] + "...",
                "scores": {
                    "bm25": round(getattr(doc, 'bm25_score', 0), 4),
                    "bert": round(getattr(doc, 'bert_score', 0), 4),
                    "llm_gamma": round(getattr(doc, 'llm_gamma', 0), 4), 
                    "final_weighted": round(getattr(doc, 'final_weighted', 0), 4)
                }
            })

    return JSONResponse(
        content={
            "signal": "RAG_ANSWER_SUCCESS",
            "answer": answer, # هنا سيتم إرساله كسطر جديد حقيقي
            "comparison_table": comparison_data,
            "metrics": metrics
        }
    )
    




@nlp_router.post("/index/search/baseline/{project_id}")
async def search_baseline(request: Request, project_id: str, search_request: SearchRequest):
    """
    المرحلة 6: نظام RAG مرجعي بسيط (Vector Search Only) للمقارنة مع نظامك المطور.
    """
    query_text = search_request.text 
    limit = search_request.limit if search_request.limit else 5

    # 1. جلب المشروع وقاعدة البيانات
    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)

    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=OpenAIRouterProvider(),
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser
    )

    # 2. البحث المتجهي البسيط
    vector_results = nlp_controller.search_vector_db_collection(
        project=project, 
        text=query_text, 
        limit=limit
    )

    if not vector_results:
        return JSONResponse(
            status_code=404,
            content={"signal": "NO_RESULTS_FOUND", "answer": "Désolé, aucune information trouvée."}
        )

    
    comparison_table = []
    for res in vector_results:
        comparison_table.append({
            "text_snippet": getattr(res, 'text', ""),
            "score": getattr(res, 'score', 0.0)
        })

    # 3. بناء سياق بسيط
    context_text = "\n\n".join([item["text_snippet"] for item in comparison_table])

    # 4. برومبت بسيط
    baseline_prompt = (
        f"Répondez à la question suivante en utilisant le contexte :\n\n"
        f"CONTEXTE:\n{context_text}\n\n"
        f"QUESTION: {query_text}\n"
        f"RÉPONSE:"
    )

    # 5. توليد الإجابة
    final_answer = nlp_controller.generation_client.generate_text(prompt=baseline_prompt)

    return JSONResponse(
        content={
            "signal": "BASELINE_RAG_SUCCESS",
            "answer": final_answer,
            "comparison_table": comparison_table, # إرجاع القطع للتقييم
            "comparison_note": "هذه إجابة البحث البسيط (Baseline) للمقارنة",
            "retrieved_count": len(comparison_table)
        }
    )
    




@nlp_router.post("/evaluate-compare-all/{project_id}")
async def evaluate_compare_all(project_id: str, request: Request):
    
    # 1. تحديد مسار ملف الأسئلة
    file_path = "assets/test_queries.json"
    
    # 2. الوصول لموديل المشروع وجلب بيانات المشروع الحالي من MongoDB
    # نستخدم db_client الموجود في تطبيق FastAPI (request.app)
    project_model = ProjectModel(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)
    
    if not project:
        return {
            "status": "Error",
            "message": f"Could not find or create project with ID: {project_id}"
        }

    # 3. إنشاء نسخة مؤقتة من الكنترولر للقيام بعملية التقييم
    # نمرر جميع العملاء (Clients) اللازمين للعمل
    temp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser
    )
    
    # 4. تعريف المراحل التي نريد مقارنتها (يمكنك إضافة BERT لاحقاً بنفس الطريقة)
    stages = [ "RAG","BASELINE","BM25","BERT","HYBRID"]
    final_comparison_matrix = {}

    # 5. الدوران على كل مرحلة وتشغيل التقييم الخاص بها
    for stage_name in stages:
        # استدعاء الدالة مع تمرير db_client مباشرة لتجنب تعديل __init__ الكنترولر
        summary = await temp_controller.run_batch_evaluation(
            test_file_path=file_path,
            project=project,
            stage=stage_name,
            db_client=request.app.db_client  # تمرير الكلاينت هنا لخدمة مرحلة BM25
        )
        # تخزين نتيجة كل مرحلة في المصفوفة النهائية
        final_comparison_matrix[stage_name] = summary

    # 6. إعادة النتيجة النهائية لـ Postman كجدول مقارنة
    return {
        "status": "Success",
        "project_id": project_id,
        "total_test_cases": 5, # أو حسب عدد الأسئلة في ملفك
        "comparison_matrix": final_comparison_matrix
    }