from ..LLMInterface import LLMInterface
from sentence_transformers import SentenceTransformer
import logging

class HuggingFaceProvider(LLMInterface):

    def __init__(self, default_input_max_characters: int=1000):
        
        self.default_input_max_characters = default_input_max_characters
        
        self.embedding_model_id = None
        self.embedding_size = None
        self.client = None 

        self.logger = logging.getLogger(__name__)

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size
        
        self.logger.info(f"Loading HuggingFace model: {model_id}...")
        
        self.client = SentenceTransformer(self.embedding_model_id)
        self.logger.info("Model loaded successfully.")

    def process_text(self, text: str):
        return text[:self.default_input_max_characters].strip()

    def embed_text(self, text: str, document_type: str = None):
        if not self.client:
            self.logger.error("HuggingFace model was not loaded. Call set_embedding_model first.")
            return None

        
        embedding = self.client.encode(text)
        
        
        return embedding.tolist()

    
    def set_generation_model(self, model_id: str):
        pass

    def generate_text(self, prompt: str, chat_history: list=[], max_output_tokens: int=None, temperature: float = None):
        return "Generation not supported in HuggingFaceProvider (Embedding only)."

    def construct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": prompt}