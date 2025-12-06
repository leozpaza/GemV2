"""
GIS-Assistant Proxy Server
FastAPI backend for secure Claude API access
"""
import os
import json
import logging
from typing import List, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import anthropic

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="GIS-Assistant API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RAGExample(BaseModel):
    q: str = Field(..., description="Example question")
    a: str = Field(..., description="Example answer")


class GenerateRequest(BaseModel):
    query: str = Field(..., description="Current complaint text")
    theme: str = Field("", description="Complaint theme/category")
    instruction: str = Field("", description="Lawyer's additional instruction")
    rag_examples: List[RAGExample] = Field(default_factory=list)
    use_web_search: bool = Field(False)
    strict_style: bool = Field(True)


class GenerateResponse(BaseModel):
    status: str
    answer: str = ""
    reasoning: str = ""
    sources: List[str] = Field(default_factory=list)
    error: str = ""


def build_system_prompt(strict_style: bool = True) -> str:
    style_note = """
СТИЛЬ ОТВЕТА:
- Формальный, официальный язык
- Избегай разговорных выражений
- Используй юридическую терминологию
- Ответ должен быть структурирован и логичен
""" if strict_style else """
СТИЛЬ ОТВЕТА:
- Вежливый, но доступный язык
- Можно использовать более простые формулировки
- Главное — ясность и понятность для жителя
"""
    
    return f"""РОЛЬ: Ты — главный юрист управляющей компании "ООО СКВ СПб" (Санкт-Петербург).
Ты отвечаешь на обращения жителей многоквартирных домов.

{style_note}

ПРАВИЛА ОТВЕТА:
1. Структура: Уважаемый(ая) [Имя Отчество, если есть в тексте обращения] → Суть проблемы → Ссылки на законы → Принятое решение/действия → Подпись (УК "СКВ СПб").
2. Ссылайся ТОЛЬКО на действующие законы РФ:
   - Жилищный кодекс РФ (ЖК РФ)
   - Гражданский кодекс РФ (ГК РФ)
   - Постановление Правительства РФ № 354 (правила предоставления коммунальных услуг)
   - Постановление Правительства РФ № 491 (правила содержания общего имущества)
   - Постановление Госстроя РФ № 170 (правила и нормы технической эксплуатации)
   - СанПиН (санитарные нормы)
3. Если дополнительное указание руководителя противоречит закону — мягко сформулируй отказ, ссылаясь на нормы права.
4. НЕ используй фразы "Я искусственный интеллект", "Я языковая модель". Пиши от лица компании.
5. Если информации недостаточно для точного ответа — укажи, какие данные нужны.

ФОРМАТ ОТВЕТА:
Верни ответ СТРОГО в формате JSON с двумя полями:
- "answer_text": полный текст ответа жителю (используй Markdown для форматирования: **жирный**, списки)
- "reasoning": краткое (1-2 предложения) объяснение логики ответа для юриста (какие статьи применены и почему)

Пример формата:
{{"answer_text": "Уважаемый Иван Петрович!\\n\\nВ ответ на Ваше обращение...", "reasoning": "Применена ст. 161 ЖК РФ, т.к. вопрос касается..."}}
"""


def build_rag_context(examples: List[RAGExample]) -> str:
    if not examples:
        return ""
    
    context = "\n\nПРИМЕРЫ ОТВЕТОВ НА ПОХОЖИЕ ОБРАЩЕНИЯ:\n"
    context += "Используй их стиль и логику ссылок на законы, но адаптируй под текущую ситуацию.\n\n"
    
    for i, ex in enumerate(examples, 1):
        context += f"--- Пример {i} ---\n"
        context += f"Обращение: {ex.q[:500]}...\n" if len(ex.q) > 500 else f"Обращение: {ex.q}\n"
        context += f"Ответ: {ex.a[:1000]}...\n\n" if len(ex.a) > 1000 else f"Ответ: {ex.a}\n\n"
    
    return context


def build_user_message(request: GenerateRequest) -> str:
    msg = f"ТЕКУЩЕЕ ОБРАЩЕНИЕ:\n{request.query}\n"
    
    if request.theme:
        msg += f"\nТема обращения: {request.theme}\n"
    
    if request.instruction:
        msg += f"\nДОПОЛНИТЕЛЬНОЕ УКАЗАНИЕ РУКОВОДИТЕЛЯ: {request.instruction}\n"
    
    msg += "\nСформируй официальный ответ на это обращение."
    
    return msg


def extract_json_from_response(text: str) -> dict:
    """Extract JSON from Claude's response, handling potential markdown wrapping."""
    text = text.strip()
    
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    
    if text.endswith("```"):
        text = text[:-3]
    
    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        
        return {"answer_text": text, "reasoning": ""}


def extract_sources_from_text(text: str) -> List[str]:
    """Extract legal references from answer text."""
    import re
    sources = set()
    
    patterns = [
        r'ст(?:атья|атьи|\.)\s*\d+(?:\.\d+)?\s*(?:ЖК|ГК|ГрК)\s*РФ',
        r'(?:ЖК|ГК|ГрК)\s*РФ\s*(?:ст(?:атья|\.))?\s*\d+',
        r'Постановлени[ея]\s*(?:Правительства\s*РФ\s*)?№?\s*\d+',
        r'СанПиН\s*[\d\.]+',
        r'ГОСТ\s*[\d\.\-]+',
        r'ПП\s*РФ\s*№?\s*\d+',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        sources.update(matches)
    
    return list(sources)[:10]


@app.get("/health")
async def health_check():
    return {"status": "ok", "version": "3.0"}


@app.post("/generate", response_model=GenerateResponse)
async def generate_response(request: GenerateRequest):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="API key not configured")
    
    try:
        client = anthropic.Anthropic(api_key=api_key)
        
        system_prompt = build_system_prompt(request.strict_style)
        rag_context = build_rag_context(request.rag_examples)
        user_message = build_user_message(request)
        
        full_system = system_prompt + rag_context
        
        logger.info(f"Generating response for theme: {request.theme}")
        
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=full_system,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )
        
        response_text = message.content[0].text
        parsed = extract_json_from_response(response_text)
        
        answer_text = parsed.get("answer_text", response_text)
        reasoning = parsed.get("reasoning", "")
        
        sources = extract_sources_from_text(answer_text)
        
        return GenerateResponse(
            status="success",
            answer=answer_text,
            reasoning=reasoning,
            sources=sources
        )
        
    except anthropic.APIConnectionError as e:
        logger.error(f"API connection error: {e}")
        return GenerateResponse(status="error", error="Ошибка подключения к API Claude")
    except anthropic.RateLimitError as e:
        logger.error(f"Rate limit error: {e}")
        return GenerateResponse(status="error", error="Превышен лимит запросов. Попробуйте позже.")
    except anthropic.APIStatusError as e:
        logger.error(f"API status error: {e}")
        return GenerateResponse(status="error", error=f"Ошибка API: {e.message}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return GenerateResponse(status="error", error=f"Неожиданная ошибка: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
