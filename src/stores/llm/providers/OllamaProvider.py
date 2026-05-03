import requests
from ..LLMInterface import LLMInterface 

class OllamaProvider(LLMInterface):
    def __init__(self):
        self.base_url ="http://localhost:11434"
        self.generation_model = "llama3"
        self.embedding_model = "nomic-embed-text" 

    def set_generation_model(self, model_id: str):
        self.generation_model = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model = model_id
        


 

    def generate_text(self, prompt: str, chat_history: list=[], max_output_tokens: int=None, temperature: float = None):
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.generation_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_output_tokens,
                "temperature": temperature or 0.3
            }
        }
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except Exception as e:
            return f"Error in Ollama Generation: {str(e)}"

    def embed_text(self, text: str, document_type: str = None):
        url = f"{self.base_url}/embeddings"
        payload = {
            "model": self.embedding_model,
            "prompt": text
        }
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json().get("embedding", [])
        except Exception as e:
            print(f"Error in Ollama Embedding: {str(e)}")
            return []

    def construct_prompt(self, prompt: str, role: str):
        
        if role == "system":
            return f"<<SYS>>\n{prompt}\n<</SYS>>\n\n"
        elif role == "user":
            return f"[INST] {prompt} [/INST]"
        else:
            return prompt
            
    
    def process_text(self, text: str):
        return text.strip().replace("\n", " ") if text else ""

