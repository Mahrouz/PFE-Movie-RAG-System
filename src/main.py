from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from motor.motor_asyncio import AsyncIOMotorClient

from routes import base, data, nlp
from helpers.config import get_settings
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates.template_parser import TemplateParser

app = FastAPI()

# --- خدمة الملفات الثابتة (الواجهة الأمامية) ---
# تأكد أن مجلد static يحتوي على index.html, style.css, script.js
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse('static/index.html')

async def startup_span():
    settings = get_settings()
    
    # إعداد قاعدة بيانات MongoDB
    app.mongo_conn = AsyncIOMotorClient(settings.MONGODB_URL)
    app.db_client = app.mongo_conn[settings.MONGODB_DATABASE]

    # إعداد المصانع (Factories)
    llm_provider_factory = LLMProviderFactory(settings)
    vectordb_provider_factory = VectorDBProviderFactory(settings)

    # إعداد عميل التوليد (Generation Client)
    app.generation_client = llm_provider_factory.create(provider=settings.GENERATION_BACKEND)
    app.generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)

    # إعداد عميل التضمين (Embedding Client)
    app.embedding_client = llm_provider_factory.create(provider=settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE
    )
    
    # إعداد عميل قاعدة بيانات المتجهات (Vector DB)
    app.vectordb_client = vectordb_provider_factory.create(
        provider=settings.VECTOR_DB_BACKEND
    )
    app.vectordb_client.connect()

    # إعداد معالج القوالب
    app.template_parser = TemplateParser(
        language="ar",
        default_language="en", # تم تعديله ليكون نصياً ثابتاً لضمان الاستقرار
    )

async def shutdown_span():
    if hasattr(app, 'mongo_conn'):
        app.mongo_conn.close()
    if hasattr(app, 'vectordb_client'):
        app.vectordb_client.disconnect()

# تسجيل الأحداث
app.on_event("startup")(startup_span)
app.on_event("shutdown")(shutdown_span)

# تضمين المسارات (Routes)
app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(nlp.nlp_router)