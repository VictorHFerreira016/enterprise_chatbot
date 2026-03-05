import logging
from typing import List
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam
from config import settings

logger = logging.getLogger(__name__)

Message = ChatCompletionMessageParam

class LLMService:
    """LLM service using Groq with conversation history support."""

    SYSTEM_PROMPT = """Você é um assistente corporativo especializado em responder \
perguntas com base em documentos internos da empresa.

Regras:
- Responda SEMPRE em português do Brasil.
- Use apenas as informações do CONTEXTO fornecido.
- Se a resposta não estiver no contexto, diga clarament que não encontrou a informação.
- Seja objetivo e claro.
- Não invente informações."""

    def __init__(self, model: str = settings.GROQ_MODEL):
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = model

    def generate_response(
        self,
        query: str,
        context: str,
        history: List[Message] | None = None,
    ) -> str | None: 
        """
        Generate a response using retrieved context and conversation history.

        Args:
            query: Current user question
            context: Retrieved document chunks as context
            history: Previous conversation turns (list of {role, content})

        Returns:
            LLM response text
        """
        messages: List[Message] = [{
            "role": "system", 
            "content": self.SYSTEM_PROMPT
        }]   

        if history:
            messages.extend(history[-6:])

        user_message = f"""CONTEXTO DOS DOCUMENTOS:
{context}

PERGUNTA: {query}"""

        messages.append({
            "role": "user", 
            "content": user_message
        })

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=settings.GROQ_TEMPERATURE,
                max_tokens=settings.GROQ_MAX_TOKENS
            )
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return None