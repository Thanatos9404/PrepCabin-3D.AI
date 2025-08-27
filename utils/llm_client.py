import requests
import json
from typing import Dict, List, Optional
from ..config import config


class LLMClient:
    def __init__(self):
        self.api_key = config.OPENROUTER_API_KEY
        self.base_url = config.OPENROUTER_BASE_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "3D Interview AI",
            "Content-Type": "application/json"
        }

    def generate_completion(self, prompt: str, model: str = None, max_tokens: int = 1000) -> str:
        model = model or config.DEFAULT_LLM_MODEL

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"]

        except Exception as e:
            if model != config.FALLBACK_LLM_MODEL:
                return self.generate_completion(prompt, config.FALLBACK_LLM_MODEL, max_tokens)
            raise Exception(f"LLM API Error: {str(e)}")

    def parse_json_response(self, prompt: str) -> Dict:
        response = self.generate_completion(prompt)
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            cleaned_response = response.strip()
            if cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[7:-3]
            elif cleaned_response.startswith("```"): \
                cleaned_response = cleaned_response[3:-3]
            return json.loads(cleaned_response)


llm_client = LLMClient()
