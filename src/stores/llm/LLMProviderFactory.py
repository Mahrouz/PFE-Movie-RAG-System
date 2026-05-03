from .LLMEnums import LLMEnums

from .providers.HuggingFaceProvider import HuggingFaceProvider


class LLMProviderFactory:
    def __init__(self, config: dict):
        self.config = config

    def create(self, provider: str):
        
        if provider == LLMEnums.HUGGINGFACE.value:
            return HuggingFaceProvider(
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS
            )

        
        return None