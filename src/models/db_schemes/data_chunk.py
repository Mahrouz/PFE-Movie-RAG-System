
from bson.objectid import ObjectId


from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Any

class Datachunk(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True
    )

    id: Optional[Any] = Field(None, alias="_id")
    chunk_text: Optional[str] = Field(default="", alias="chunk_text")
    chunk_metadata: dict = Field(default_factory=dict, alias="chunk_metadata")
    chunk_order: int = Field(default=0, alias="chunk_order")
    # التغيير الجوهري هنا: نجعله str ليتوافق مع "film"
    chunk_project_id: str = Field(..., alias="chunk_project_id") 

    @classmethod 
    def get_indexes(cls):
        return [
            {
                "key": [
                    ("chunk_project_id", 1)
                ],
                "name": "idx_project_chunks", # أزلنا كلمة unique لأن المشروع الواحد له قطع كثيرة
                "unique": False
            }
        ]

class RetrievedDocument(BaseModel):
    text: str
    score: Optional[float] = 0.0
    bert_score: Optional[float] = 0.0
    bm25_score: Optional[float] = 0.0
    # أضف هذين السطرين هنا ضروري جداً
    llm_gamma: Optional[float] = 0.0 
    final_weighted: Optional[float] = 0.0
    scores: dict = {}