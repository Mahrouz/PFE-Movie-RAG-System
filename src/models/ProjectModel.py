from .BaseDataModel import BaseDataModel
from .db_schemes import Project
from .enums.DataBaseEnum import DataBaseEnum

class ProjectModel(BaseDataModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]

    @classmethod 
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_PROJECT_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]
            indexes = Project.get_indexes()
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"]
                )

    async def create_project(self, project: Project):
        # التأكد من تحويل المعرف لنص قبل الإدخال لضمان توحيد النوع في MongoDB
        project_dict = project.dict(by_alias=True, exclude_unset=True)
        # نضمن أن project_id مخزن كنص مهما كانت المدخلات
        project_dict["project_id"] = str(project.project_id) 
        
        result = await self.collection.insert_one(project_dict)
        # الاحتفاظ بـ _id الخاص بـ MongoDB كمرجع داخلي فقط إذا لزم الأمر
        return project

    async def get_project_or_create_one(self, project_id: str):
        # البحث عن المشروع باستخدام الاسم النصي (مثل "film")
        record = await self.collection.find_one({
            "project_id": str(project_id)
        })   

        if record is None:
            # إنشاء مشروع جديد بالاسم النصي الذي اخترته أنت
            project = Project(project_id=str(project_id))
            project = await self.create_project(project=project)
            return project
            
        return Project(**record)
    
    async def get_all_projects(self, page: int = 1, page_size: int = 10):
        total_documents = await self.collection.count_documents({}) # تصحيح اسم الدالة من count_document لـ count_documents

        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1
            
        cursor = self.collection.find().skip((page - 1) * page_size).limit(page_size)
        projects = []
        async for document in cursor:
            projects.append(Project(**document))
        
        return projects, total_pages