# LLM Knowledge Extractor

A prototype that extracts structured knowledge from unstructured text using OpenAI's LLM. Analyzes text to generate summaries, extract topics, detect sentiment, and identify keywords.

## Quick Start

```bash
# 1. Install dependencies
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# 2. Start PostgreSQL
docker-compose up -d

# 3. Set environment variables
# Create .env file with:
# OPENAI_API_KEY=your_key_here
# DATABASE_URL=postgresql://postgres:postgres@localhost:5432/llm_extractor

# 4. Run the application
python -m uvicorn app.main:app --reload

# 5. Open browser
# Web UI: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

## Design Choices

I chose **FastAPI** for its automatic API documentation and built-in validation with Pydantic. The code uses a **service layer pattern** to separate business logic (LLM calls, keyword extraction) from API routes, making it testable and maintainable. **PostgreSQL** with JSON columns provides flexible storage for variable-length arrays (topics, keywords) while maintaining relational benefits. I implemented **OpenAI's structured outputs** with JSON schema to guarantee valid responses without manual parsing. **Custom keyword extraction** uses simple frequency counting with stop-word filtering to demonstrate algorithmic thinking without requiring heavy NLP libraries.

## Trade-offs (Due to Time)

Given the 2-hour timebox, I made these trade-offs:

- **No automated tests** - Would add pytest with unit tests for services and integration tests for API endpoints
- **Auto-create tables on startup** - Production would use Alembic migrations for versioned schema changes
- **Simple keyword extraction** - Could use spaCy for proper POS tagging to identify nouns more accurately
- **Both API + UI** - Assignment only required one, but UI helps demonstrate functionality
- **Basic search** - Uses string matching on JSON columns; production would use PostgreSQL full-text search, elasticsearch or vector embeddings
- **No authentication** - Production API would require API keys or OAuth
- **No rate limiting** - Should limit requests to prevent abuse and manage OpenAI costs

## Features

✅ **Input & Processing**
- Text input via API (`POST /analyze`) or web UI
- OpenAI GPT-4o-mini generates 1-2 sentence summaries
- Extracts title, 3 topics, and sentiment
- Custom keyword extraction (top 3 most frequent words, excluding stop words)

✅ **Persistence**
- PostgreSQL database stores all analyses
- JSON columns for topics and keywords

✅ **API & UI**
- `POST /api/v1/analyze` - Analyze and store text
- `GET /api/v1/search?query=xyz` - Search by topic/keyword
- `GET /api/v1/analyses` - List all analyses
- Web UI at http://localhost:8000

✅ **Robustness**
- Empty input validation (returns 400 error)
- LLM API failure handling (returns 503 error without crashing)
- Structured error responses

## Project Structure

```
app/
├── config.py       # Environment configuration
├── database.py     # SQLAlchemy setup
├── models.py       # Database models
├── schemas.py      # Pydantic validation schemas
├── services.py     # Business logic (LLM, keywords, analysis)
└── main.py         # FastAPI routes

static/
└── index.html      # Web UI

docker-compose.yml  # PostgreSQL container
requirements.txt    # Python dependencies
```

## Example API Usage

```bash
# Analyze text
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your article text here..."}'

# Search analyses
curl "http://localhost:8000/api/v1/search?query=technology"
```

## Tech Stack

- **Backend**: Python 3.11 + FastAPI
- **Database**: PostgreSQL 15
- **LLM**: OpenAI GPT-4o-mini with structured outputs
- **Validation**: Pydantic
- **Deployment**: Docker + Docker Compose

## What This Demonstrates

- Clean architecture with service layer separation
- Dependency injection for testability
- Structured outputs for reliable LLM responses
- Custom algorithmic logic (keyword extraction)
- Proper error handling and validation
- Full-stack capability (API + UI)
- Production-ready patterns (connection pooling, logging, type hints)
