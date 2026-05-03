from helpers.config import get_settings, Settings
from controllers import DataController,ProjectController,ProcessController
from fastapi import FastAPI, APIRouter, Depends, UploadFile, Request,status
from models import ResponseSignal
from fastapi.responses import JSONResponse
import aiofiles
import os
from .schemes.data import ProcessRequest
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from models.AssetModel import AssetModel
from models.db_schemes import Datachunk,Asset
from bson.objectid import ObjectId
from models.enums.AssetTypeEnum import AssetTypeEnum
data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)
@data_router.post("/upload/{project_id}")
async def upload_data(request: Request, project_id: str, file: UploadFile,
                      app_settings: Settings = Depends(get_settings)):
    
    project_model=await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project =await project_model.get_project_or_create_one(
        project_id=project_id
    )
 

    data_controller=DataController()
    is_valid,result_signal= data_controller.validate_uploaded_file(file=file)
    if not is_valid :
        return JSONResponse(
            content={
                  "signal":result_signal
            }
        )
    
    project_dir_path=ProjectController().get_project_path(project_id=project_id)

    file_path,file_id=data_controller.generate_unique_filepath(
        orig_file_name=file.filename,
        project_id =project_id
    )
    async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                await f.write(chunk)

    
    asset_model= await AssetModel.create_instance(
        db_client=request.app.db_client
    )


    asset_resource = Asset(

        asset_project_id=str(project_id), 
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=os.path.getsize(file_path)
    )

    asset_record=await asset_model.create_asset(asset=asset_resource)

    return JSONResponse(
            
            content={
                "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id":str (asset_record.id),
                "project_id":project_id
               
     
                
            }
        )

    
@data_router.post("/process/{project_id}")
async def process_endpoint(request: Request, project_id: str, process_request: ProcessRequest):
    file_id = process_request.file_id
    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size
    do_reset = process_request.do_reset

    project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)


    project_files_ids = []
    if process_request.file_id:
        project_files_ids = [process_request.file_id]
    else:
        asset_model = await AssetModel.create_instance(db_client=request.app.db_client)
        project_files = await asset_model.get_all_project_assets(
            asset_project_id=str(project_id),
            asset_type=AssetTypeEnum.FILE.value
        )
        project_files_ids = [record["asset_name"] for record in project_files]

    if len(project_files_ids) == 0:
        return JSONResponse(content={"signal": ResponseSignal.NO_FILES_ERROR.value})

    process_controller = ProcessController(project_id=project_id)
    chunk_model = await ChunkModel.create_instance(db_client=request.app.db_client)

    if do_reset == 1:
        await chunk_model.delete_chunks_by_project_id(project_id=project.project_id)

    no_records = 0
    no_files = 0

    for file_id in project_files_ids:
        file_content = process_controller.get_file_content(file_id=file_id)
        file_chunks = process_controller.process_file_content(
            file_content=file_content, file_id=file_id,
            chunk_size=chunk_size, overlap_size=overlap_size
        )

        if file_chunks:
            file_chunks_records = [
                Datachunk(
                    chunk_text=chunk.page_content,
                    chunk_metadata=chunk.metadata,
                    chunk_order=i+1,
                    chunk_project_id=project.project_id
                )
                for i, chunk in enumerate(file_chunks)
            ]
            
            
            no_records += await chunk_model.insert_many_chunks(chunks=file_chunks_records)
            no_files += 1


    all_project_chunks = await chunk_model.get_project_chunks(
        project_id=project_id,
        page_size=None 
    )

    if all_project_chunks:
        from controllers import NLPController
        nlp_controller = NLPController(
            vectordb_client=request.app.vectordb_client,
            generation_client=request.app.generation_client,
            embedding_client=request.app.embedding_client,
            template_parser=request.app.template_parser
        )
        
        

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_records,
            "processed_files": no_files
        }
    )