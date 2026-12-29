from fastapi import FastAPI

from app.api.chat import router as chat_router


def create_app() -> FastAPI:
    application = FastAPI(title="LLM Inference Gateway", version="0.1.0")
    application.include_router(chat_router)
    return application


app = create_app()
