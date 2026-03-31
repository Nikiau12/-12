from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import os

app = FastAPI()

def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=api_key)

class TranslateRequest(BaseModel):
    text: str
    source_language: str = "English"
    target_language: str = "Russian"

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/translate")
def translate(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")

    try:
        client = get_client()
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are a translation engine. "
                        "Translate accurately and briefly. "
                        "Return only the translation, no explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Translate from {req.source_language} to {req.target_language}: {text}",
                },
            ],
        )

        return {"translation": response.output_text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
