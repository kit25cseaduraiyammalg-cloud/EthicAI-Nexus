from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .analyzer import audit, llm_check, rule_check

app = FastAPI(title="Ethical AI Analyzer")
INDEX = Path(__file__).parent.parent / "frontend" / "index.html"

class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=10000)

@app.get("/")
def home():
    return FileResponse(INDEX)

@app.post("/api/text")
def analyze_text(body: TextIn):
    result = {"rule_findings": rule_check(body.text), "ai_review": None, "ai_error": None}
    try:
        result["ai_review"] = llm_check(body.text)
    except Exception as e:
        result["ai_error"] = f"AI review failed: {type(e).__name__}"
    return result

@app.post("/api/audit")
def audit_csv(file: UploadFile = File(...), group_col: str = Form(...),
              pred_col: str = Form(...), actual_col: str = Form(""),
              positive: str = Form("1")):
    data = file.file.read(2_000_001)
    if len(data) > 2_000_000:
        raise HTTPException(413, "CSV must be under 2 MB.")
    try:
        return audit(data.decode("utf-8-sig"), group_col, pred_col, actual_col, positive)
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, str(e))
