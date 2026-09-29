from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.rag_pipeline import answer_question

app = FastAPI(
    title="Enterprise AI Knowledge Platform",
    description="RAG-based enterprise document question answering API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Platform API is running"
    }


@app.get("/ask")
def ask_question(question: str):
    result = answer_question(question)

    return result