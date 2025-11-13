from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from datetime import datetime


class AnalyzeRequest(BaseModel):
    """Request model for text analysis."""
    
    text: str = Field(..., min_length=1, description="Text to analyze")
    
    @field_validator('text')
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace only")
        return v


class AnalyzeResponse(BaseModel):
    """Response model for text analysis results."""
    
    id: int
    original_text: str
    summary: str
    title: Optional[str]
    topics: List[str]
    sentiment: str
    keywords: List[str]
    created_at: datetime
    
    class Config:
        from_attributes = True


class SearchResponse(BaseModel):
    """Response model for search results."""
    
    results: List[AnalyzeResponse]
    count: int


