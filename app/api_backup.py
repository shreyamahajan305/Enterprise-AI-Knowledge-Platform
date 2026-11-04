from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.rag_pipeline import answer_question
from app.index_documents import index_documents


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


DOCUMENT_FOLDER = Path("data/documents")
DOCUMENT_FOLDER.mkdir(parents=True, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Platform API is running"
    }


@app.get("/ask")
def ask_question(question: str):
    result = answer_question(question)
    return result


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    file_path = DOCUMENT_FOLDER / file.filename

    file_content = await file.read()

    file_path.write_bytes(file_content)

    # Automatically index the uploaded document
    index_documents()

    return {
        "message": "Document uploaded and indexed successfully",
        "filename": file.filename
    }