import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class GeminiService:
    def __init__(self):
        api_key = os.getenv('GEMINI_API_KEY')

        if not api_key:
            raise ValueError('GEMINI_API_KEY environment variable not set')

        self.client = genai.Client(api_key=api_key)
        model_id = 'gemini-2.5-flash'
        self.model_id = os.getenv('GEMINI_MODEL', model_id)

    def build_learning_plan(self, learning_goals: str) -> str:
        """Generate a personalized language learning plan."""
        prompt = f"""You are an expert language learning coach. Based on the provided information,
        create a personalized study plan and provide detailed reasoning including:
        1. Weekly learning schedule
        2. Vocabulary and grammar priorities
        3. Speaking, listening, reading, and writing exercises
        4. Useful resources and practice methods
        5. Motivation, tracking, and review strategy

        Learning Goals:
        {learning_goals}

        Provide a thorough language learning plan with clear structure and practical advice."""

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                ),
            )
            return response.text
        except Exception as exc:
            return f'Error generating learning plan: {exc}'
