import logging

from dotenv import load_dotenv
from fastapi import FastAPI

from api.routes import chat, upload

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

app = FastAPI(
    title="AutoML Agent API",
    description="An API for interacting with a natural-language-driven ML system.",
)

app.include_router(upload.router)
app.include_router(chat.router)


@app.get("/")
def read_root():
    return {"message": "Welcome to the AutoML Agent API."}
