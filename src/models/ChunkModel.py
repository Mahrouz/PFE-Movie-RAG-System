from .BaseDataModel import BaseDataModel
from .db_schemes import Datachunk
from .enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId
from pymongo import InsertOne
from typing import Any

class ChunkModel(BaseDataModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        # تحديد الكوليكشن الصحيحة للقطع (Chunks)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]

    @classmethod 
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        try:
            indexes = Datachunk.get_indexes()
            for index in indexes:
                try:
                # وضع الـ try هنا يضمن استمرار الحلقة حتى لو فشل فهرس واحد
                    await self.collection.create_index(
                         index["key"],
                         name=index["name"],
                         unique=index["unique"]
                     )
                except Exception as inner_e:
                # سيطبع الخطأ ويكمل للذي يليه
                    print(f"Skipping index {index.get('name')}: {inner_e}")
        except Exception as e:
                    print(f"Critical error in init_collection: {e}")

    


    async def insert_many_chunks(self, chunks: list, batch_size: int = 100):
        if not chunks: return 0
        
        # تحويل الكائنات إلى قواميس قبل البدء
        operations = [
            InsertOne(chunk.dict(by_alias=True, exclude_none=True))
            for chunk in chunks
        ]
        
        # تنفيذ العملية دفعة واحدة وانتظار التأكيد الكامل
        result = await self.collection.bulk_write(operations, ordered=False)
        
        # إضافة هذه السطر لضمان أن البيانات أصبحت قابلة للبحث فوراً (لأغراض الـ PFE فقط)
        print(f"Successfully inserted {result.inserted_count} chunks.")
        return result.inserted_count
    async def create_chunk(self, chunk: Datachunk):
        result = await self.collection.insert_one(chunk.dict(by_alias=True, exclude_unset=True))
        chunk._id = result.inserted_id
        return chunk

    async def get_chunk(self, chunk_id: str):
        result = await self.collection.find_one({
            "_id": ObjectId(chunk_id)
        })

        if result is None:
            return None
        
        return Datachunk(**result)

   
    async def delete_chunks_by_project_id(self, project_id: Any):
        # محاولة التحويل لـ ObjectId لضمان حذف كافة الأشكال
        query_id_obj = None
        try:
            query_id_obj = ObjectId(project_id)
        except:
            pass

        result = await self.collection.delete_many({
            "$or": [
                {"chunk_project_id": project_id},
                {"chunk_project_id": str(project_id)},
                {"chunk_project_id": query_id_obj}
            ]
        })

        return result.deleted_count
    
    async def get_project_chunks(self, project_id, page_no: int = 1, page_size: int = None):
        # 1. تجهيز كافة أشكال الـ ID الممكنة
        query_id_str = str(project_id)
        
        search_query = {
            "$or": [
                {"chunk_project_id": query_id_str},
                {"project_id": query_id_str}
            ]
        }

        # 2. جلب البيانات من MongoDB
        # التعديل هنا: إذا كانت page_size تساوي None، سيتم جلب كل البيانات دفعة واحدة
        if page_size is None:
            cursor = self.collection.find(search_query)
        else:
            cursor = self.collection.find(search_query).skip(
                (page_no - 1) * page_size
            ).limit(page_size)
        
        records = await cursor.to_list(length=None)

        # 3. تنظيف البيانات ومعالجة مشكلة الحقول
        cleaned_records = []
        for record in records:
            text_value = record.get("chunk_text") or record.get("chunk_text ") or record.get("text")

            # إزالة _id إذا كان None لتجنب مشاكل الـ Pydantic
            if record.get("_id") is None:
                record.pop("_id", None)
            
            if text_value:
                record["chunk_text"] = str(text_value)
                
                # إكمال الحقول الناقصة بقيم افتراضية
                if "chunk_metadata" not in record: record["chunk_metadata"] = {}
                if "chunk_order" not in record: record["chunk_order"] = 0
                if "chunk_project_id" not in record: record["chunk_project_id"] = str(project_id)

                try:
                    cleaned_records.append(Datachunk(**record))
                except Exception as e:
                    print(f"DEBUG: Validation Error for record {record.get('_id')}: {e}")

        print(f"Final valid chunks to be processed: {len(cleaned_records)}")
        print(f"-------------------\n")

        return cleaned_records

