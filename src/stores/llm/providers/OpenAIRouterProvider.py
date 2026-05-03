import requests
from ..LLMInterface import LLMInterface 
from helpers.config import get_settings
from typing import Union, List # أضف هذا السطر في الأعلى
class OpenAIRouterProvider(LLMInterface):
    def __init__(self, api_key: str = None):
        
        self.base_url = "https://openrouter.ai/api/v1" 
        self.api_key = get_settings().OPENROUTER_API_KEY
        self.generation_model = "meta-llama/llama-3-8b-instruct" # يمكنك تغيير الموديل حسب المتاح مجاناً
        self.embedding_model = "text-embedding-3-small"

    def set_generation_model(self, model_id: str):
        self.generation_model = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model = model_id

    def generate_text(self, prompt: str, chat_history: list=[], max_output_tokens: int=None, temperature: float = None):
        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.generation_model,
            "messages": chat_history + [{"role": "user", "content": prompt}],
            "max_tokens": max_output_tokens,
            "temperature": temperature or 0.3
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        except Exception as e:
            return f"Error in OpenAI Router Generation: {str(e)}"

    # بدلاً من text: str | list
    def embed_text(self, text: Union[str, List[str]], document_type: str = None):
        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
    
    # تحويل النص المفرد إلى قائمة لتوحيد المعالجة
        input_data = [text] if isinstance(text, str) else text
    
        payload = {
            "model": self.embedding_model,
            "input": input_data
        }
    
        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json().get("data", [])
        
        # إذا أرسلنا قائمة، نرجع قائمة متجهات، وإذا أرسلنا نصاً نرجع متجهاً واحداً
            if isinstance(text, list):
               return [item.get("embedding", []) for item in data]
            return data[0].get("embedding", []) if data else []
        
        except Exception as e:
            print(f"Error in OpenAI Router Batch Embedding: {str(e)}")
            return [] if isinstance(text, list) else []
    
    def construct_prompt(self, prompt: str, role: str):
        # الـ APIs المتوافقة مع OpenAI تستخدم نظام الـ Messages (Dict) 
        # لذا عادة لا نحتاج لتنسيق يدوي مثل [INST]
        return prompt
    
    def process_text(self, text: str):
        return text.strip().replace("\n", " ") if text else ""