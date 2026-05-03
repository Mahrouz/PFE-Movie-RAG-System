from pydantic import BaseModel, Field, validator, ConfigDict
from typing import Optional
from bson.objectid import ObjectId

class Project(BaseModel):  
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)  
    
    # استخدام alias لضمان التوافق مع MongoDB _id
    id: Optional[ObjectId] = Field(None, alias="_id") 
    project_id: str = Field(..., min_length=1)

    @validator('project_id')
    def validate_project_id(cls, value):
        # التأكد من تحويل القيمة لنص أولاً
        value_str = str(value)
        # إزالة قيد isalnum() إذا كنت تريد السماح بشرطات (_) أو مسافات
        # إذا كنت تريد السماح فقط بالحروف والأرقام، اتركها كما هي
       
        return value_str

    @classmethod 
    def get_indexes(cls):
        return [
            {
                "key": [
                    ("project_id", 1)
                ],
                "name": "project_id_index_1",
                "unique": True
            }
        ]