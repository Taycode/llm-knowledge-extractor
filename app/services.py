import re
import json
from collections import Counter
from typing import List, Dict, Any, Literal
from openai import OpenAI
from pydantic import BaseModel
from sqlalchemy.orm import Session
from fastapi import Depends
from app.config import settings
from app.models import Analysis


class LLMServiceError(Exception):
    """Custom exception for LLM service errors."""
    pass


class AnalysisSchema(BaseModel):
    """Structured output schema for LLM analysis."""
    summary: str
    title: str
    topics: List[str]
    sentiment: Literal["positive", "neutral", "negative"]


class KeywordExtractor:
    """Extract top 3 keywords using frequency analysis."""
    
    # Most common words to filter out
    STOP_WORDS = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'is', 'was', 'are', 'been', 'this', 'that', 'it'
    }
    
    def extract_keywords(self, text: str) -> List[str]:
        """Extract top 3 most frequent words (excluding stop words)."""
        if not text:
            return []
        
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        filtered = [w for w in words if w not in self.STOP_WORDS]
        
        return [word for word, _ in Counter(filtered).most_common(3)]


class LLMService:
    """OpenAI LLM service with structured outputs."""
    
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze text and extract structured metadata using OpenAI."""
        try:
            prompt = f"""Analyze the following text and provide:
1. A 1-2 sentence summary
2. A title (if the text has one, extract it; otherwise generate a concise title)
3. Exactly 3 key topics or themes
4. Sentiment analysis (classify as: positive, neutral, or negative)

Text to analyze:
{text}"""

            # Use JSON schema mode for structured output
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that analyzes text and extracts structured information. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "text_analysis",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "summary": {
                                    "type": "string",
                                    "description": "A 1-2 sentence summary of the text"
                                },
                                "title": {
                                    "type": "string",
                                    "description": "Extracted or generated title for the text"
                                },
                                "topics": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "List of 3 key topics",
                                    "minItems": 3,
                                    "maxItems": 3
                                },
                                "sentiment": {
                                    "type": "string",
                                    "enum": ["positive", "neutral", "negative"],
                                    "description": "Overall sentiment"
                                }
                            },
                            "required": ["summary", "title", "topics", "sentiment"],
                            "additionalProperties": False
                        }
                    }
                },
                temperature=0.1,
                max_tokens=500
            )
            
            # Extract and parse the response
            content = response.choices[0].message.content
            
            if not content:
                raise LLMServiceError("OpenAI returned empty response")
            
            # Parse the JSON response
            result = json.loads(content)
            
            # Validate with Pydantic
            validated = AnalysisSchema(**result)
            
            # Convert to dict
            result = {
                "summary": validated.summary,
                "title": validated.title,
                "topics": validated.topics[:3],
                "sentiment": validated.sentiment
            }
            
            return result
            
        except Exception as e:
            raise LLMServiceError(f"OpenAI API error: {str(e)}")


class AnalysisService:
    """Orchestrates LLM analysis and keyword extraction."""
    
    def __init__(self, llm_service: LLMService, keyword_extractor: KeywordExtractor):
        self.llm_service = llm_service
        self.keyword_extractor = keyword_extractor
    
    def process_and_store_analysis(self, text: str, db: Session) -> Analysis:
        """Process text with LLM + keywords, then save to database."""
        # Step 1: LLM analysis
        llm_results = self.llm_service.analyze_text(text)
        
        # Step 2: Keyword extraction
        keywords = self.keyword_extractor.extract_keywords(text)
        
        # Step 3: Create and store analysis
        analysis = Analysis(
            original_text=text,
            summary=llm_results["summary"],
            title=llm_results.get("title"),
            topics=llm_results["topics"],
            sentiment=llm_results["sentiment"],
            keywords=keywords
        )
        
        db.add(analysis)
        db.commit()
        db.refresh(analysis)
        
        return analysis


# Simple dependency injection for FastAPI
def get_llm_service() -> LLMService:
    return LLMService(api_key=settings.openai_api_key)


def get_keyword_extractor() -> KeywordExtractor:
    return KeywordExtractor()


def get_analysis_service(
    llm_service: LLMService = Depends(get_llm_service),
    keyword_extractor: KeywordExtractor = Depends(get_keyword_extractor)
) -> AnalysisService:
    return AnalysisService(llm_service, keyword_extractor)


