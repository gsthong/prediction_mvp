from pydantic_settings import BaseSettings
from pydantic import Field

class AppSettings(BaseSettings):
    APP_HOST: str = Field(default="127.0.0.1")
    APP_PORT: int = Field(default=8000)
    LOG_LEVEL: str = Field(default="INFO")
    MARKET_B: float = Field(default=50.0)
    MARKET_FEE: float = Field(default=0.0)
    DECISION_TAU: float = Field(default=0.05)
    DECISION_CAP: float = Field(default=0.1)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
