from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import or_, cast, String
from typing import Optional
import logging

from app.database import engine, Base, get_db
from app.models import Analysis
from app.schemas import AnalyzeRequest, AnalyzeResponse, SearchResponse
from app.services import (
    AnalysisService,
    LLMServiceError,
    get_analysis_service,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI application
app = FastAPI(
    title="LLM Knowledge Extractor",
    description="Extract structured knowledge from unstructured text using LLMs",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Startup event to create database tables
@app.on_event("startup")
async def startup_event():
    """Create database tables on application startup."""
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created successfully")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the web UI."""
    try:
        with open("static/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>UI not found</h1><p>Please ensure static/index.html exists.</p>",
            status_code=404
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "LLM Knowledge Extractor"}


@app.post("/api/v1/analyze", response_model=AnalyzeResponse, status_code=201)
async def analyze_text(
    request: AnalyzeRequest,
    db: Session = Depends(get_db),
    analysis_service: AnalysisService = Depends(get_analysis_service),
):
    """
    Analyze text and extract structured information.
    
    This endpoint:
    1. Validates the input text
    2. Uses an LLM to generate a summary and extract metadata
    3. Extracts keywords using custom logic
    4. Stores the results in the database
    5. Returns the complete analysis
    
    Args:
        request: Text to analyze
        db: Database session
        analysis_service: Service for processing analysis
        
    Returns:
        Complete analysis with summary, topics, sentiment, and keywords
        
    Raises:
        400: If input text is empty
        503: If LLM service is unavailable
    """
    try:
        # Process the text through the analysis pipeline
        logger.info(f"Processing text analysis (length: {len(request.text)} chars)")
        
        analysis = analysis_service.process_and_store_analysis(
            text=request.text,
            db=db
        )
        
        logger.info(f"Analysis completed successfully (ID: {analysis.id})")
        
        return AnalyzeResponse.model_validate(analysis)
        
    except LLMServiceError as e:
        logger.error(f"LLM service error: {str(e)}")
        raise HTTPException(
            status_code=503,
            detail=f"LLM service unavailable: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Unexpected error during analysis: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.get("/api/v1/search", response_model=SearchResponse)
async def search_analyses(
    query: Optional[str] = Query(None, description="Search term for topics or keywords"),
    db: Session = Depends(get_db),
):
    """
    Search for analyses by topic or keyword.
    
    This endpoint searches through stored analyses and returns those
    that contain the search query in their topics or keywords.
    
    Args:
        query: Search term (searches in topics and keywords)
        db: Database session
        
    Returns:
        List of matching analyses with metadata
    """
    try:
        logger.info(f"Searching analyses with query: {query}")
        
        if query:
            # Search in topics, keywords, and title
            # Cast JSON columns to text for searching
            search_filters = [
                cast(Analysis.topics, String).ilike(f"%{query}%"),
                cast(Analysis.keywords, String).ilike(f"%{query}%"),
            ]
            
            # Add title search only if title is not null
            search_filters.append(
                Analysis.title.ilike(f"%{query}%")
            )
            
            analyses = db.query(Analysis).filter(
                or_(*search_filters)
            ).order_by(Analysis.created_at.desc()).all()
        else:
            # Return all analyses if no query provided
            analyses = db.query(Analysis).order_by(
                Analysis.created_at.desc()
            ).limit(50).all()
        
        results = [AnalyzeResponse.model_validate(a) for a in analyses]
        
        logger.info(f"Search returned {len(results)} results")
        
        return SearchResponse(results=results, count=len(results))
        
    except Exception as e:
        logger.error(f"Error during search: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Search error: {str(e)}"
        )


@app.get("/api/v1/analyses", response_model=SearchResponse)
async def list_analyses(
    limit: int = Query(50, ge=1, le=100, description="Maximum number of results"),
    offset: int = Query(0, ge=0, description="Number of results to skip"),
    db: Session = Depends(get_db),
):
    """
    List all analyses with pagination.
    
    Args:
        limit: Maximum number of results to return (1-100)
        offset: Number of results to skip for pagination
        db: Database session
        
    Returns:
        Paginated list of analyses
    """
    try:
        analyses = db.query(Analysis).order_by(
            Analysis.created_at.desc()
        ).offset(offset).limit(limit).all()
        
        results = [AnalyzeResponse.model_validate(a) for a in analyses]
        
        # Get total count
        total_count = db.query(Analysis).count()
        
        return SearchResponse(results=results, count=total_count)
        
    except Exception as e:
        logger.error(f"Error listing analyses: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error listing analyses: {str(e)}"
        )


# Exception handler for validation errors
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom handler for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "status_code": exc.status_code}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


