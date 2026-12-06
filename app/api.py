
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.rag_pipeline import answer_question
from app.incremental_indexer import index_single_document


app = FastAPI(
    title="Enterprise AI Knowledge Platform",
    description="RAG-based enterprise document question answering API",
    version="1.1.0"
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


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Platform API is running",
        "version": "1.1.0"
    }


@app.get("/ask", response_model=AskResponse)
def ask_question(question: str):

    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    result = answer_question(question)

    citations = []

    for index, source in enumerate(result.get("sources", []), start=1):
        citations.append({
            "citation_number": index,
            "document": source["document"],
            "chunk_id": source["chunk_id"],
            "evidence": source["evidence"]
        })

    return {
        "question": result["question"],
        "answer": result["answer"],
        "sources": citations
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    file_path = DOCUMENT_FOLDER / Path(file.filename).name

    if file_path.suffix.lower() not in [".pdf", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    file_content = await file.read()

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    file_path.write_bytes(file_content)

    try:
        index_single_document(file_path)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document indexing failed: {str(e)}"
        )

    return {
        "message": "Document uploaded and indexed successfully",
        "filename": file_path.name
    }
