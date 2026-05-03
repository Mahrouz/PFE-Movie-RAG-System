from enum import Enum
class ResponseSignal(Enum):

    FILE_VALIDATED_SUCCESS = "file_validate_successfully"
    FILE_TYPE_NOT_SUPPORTED = "file_type_not_supported"
    FILE_SIZE_EXCEEDED = "file_size_exceeded"
    FILE_UPLOAD_SUCCESS = "file_upload_success"
    FILE_UPLOAD_FAILED = "file_upload_failed"
    PROCESSING_SUCCESS="processing_success"
    PROCESSING_FAILED="processing_failed"
    NO_FILES_ERROR ="not_found_files"
    FILE_ID_ERROR = "no_file_found_with_this_id"
    PROJECT_NOT_FOUND_ERROR="project_not_found"
    INSERT_INTO_VECTORDB_ERROR="INSERT_INTO_VECTORDB_ERROR"
    INSERT_INTO_VECTORDB_SUCCESS="INSERT_INTO_VECTORDB_SUCCESS"
    VECTORDB_COLLECTION_RETRIEVED="VECTORDB_COLLECTION_RETRIEVED"
    VECTORDB_SEARCH_ERROR="VECTORDB_SEARCH_ERROR"
    VECTORDB_SEARCH_SUCCESS="VECTORDB_SEARCH_SUCCESS"
    RAG_ANSWER_ERROR="RAG_ANSWER_ERROR"
     
    RAG_ANSWER_SUCCESS="RAG_ANSWER_SUCCESS"
