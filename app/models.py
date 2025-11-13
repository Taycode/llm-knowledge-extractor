from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from sqlalchemy.sql import func
from app.database import Base


class Analysis(Base):
    """Database model for storing text analysis results."""
    
    __tablename__ = "analyses"
    
    id = Column(Integer, primary_key=True, index=True)
    original_text = Column(Text, nullable=False)
    summary = Column(Text, nullable=False)
    title = Column(String, nullable=True)
    topics = Column(JSON, nullable=False)  # List of 3 topics
    sentiment = Column(String, nullable=False)  # positive/neutral/negative
    keywords = Column(JSON, nullable=False)  # List of 3 keywords
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def __repr__(self):
        return f"<Analysis(id={self.id}, title='{self.title}', sentiment='{self.sentiment}')>"


