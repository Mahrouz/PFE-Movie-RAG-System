from .BaseController import BaseController
from .ProjectController import ProjectController
import os
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import ProcessingEnum


from stores.llm.templates.locales.ar.rag import system_prompt, document_prompt, footer_prompt

class ProcessController(BaseController):
    
    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)
    
    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]
    
    def get_file_loader(self, file_id: str):
        file_txt = self.get_file_extension(file_id=file_id)
        file_path = os.path.join(
            self.project_path,
            file_id
        )

        if file_txt == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")
        
        if file_txt == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)
        
        if file_txt == ProcessingEnum.CSV.value:
           return CSVLoader(file_path)
        
        return None

    def get_file_content(self, file_id: str):
        loader = self.get_file_loader(file_id=file_id)
        return loader.load()

    def process_file_content(self, file_content: list, file_id: str, 
                             chunk_size: int = 100, overlap_size: int = 20):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len
        )

        file_content_texts = [
            rec.page_content
            for rec in file_content
        ]

        file_content_metadata = [
            rec.metadata
            for rec in file_content
        ]

        chunks = text_splitter.create_documents(
            file_content_texts,
            metadatas=file_content_metadata
        )

        return chunks

    
    
    def get_combined_prompt(self, query: str, retrieved_chunks: list):

        full_prompt = system_prompt.template + "\n\n"
        
        
        documents_context = ""
        for i, chunk in enumerate(retrieved_chunks):
            
            documents_context += document_prompt.substitute(
                doc_num=i + 1,
                chunk_text=chunk.page_content
            ) + "\n"
        
        
        full_prompt += documents_context + "\n"
        full_prompt += footer_prompt.substitute(
            query=query
        )
        
        return full_prompt