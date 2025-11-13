from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""
    
    openai_api_key: str
    database_url: str
    
    class Config:
        env_file = ".env"


settings = Settings()


