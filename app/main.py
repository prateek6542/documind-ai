
from fastapi import FastAPI

app = FastAPI(
    title="DocuMind AI",
    description="An AI-powered document research assistant",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "project": "DocuMind AI",
        "status": "running",
        "message": "Your AI project has started!",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
