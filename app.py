import os
import json
from typing import Optional
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
from invoice_rag import InvoiceRAGSystem
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

APP_TITLE = "Invoice RAG API"
APP_VERSION = "1.1.1"

MAPPING_FILE = os.getenv("MAPPING_FILE", "allClientInvoices.json")
INVOICES_DIR = os.getenv("INVOICES_DIR", "./invoices")
API_KEY = os.getenv("API_KEY")  # Optional

rag: Optional[InvoiceRAGSystem] = None

def _load_rag():
    """
    Initialize the RAG system and ingest invoices.
    """
    global rag
    rag = InvoiceRAGSystem(mapping_file=MAPPING_FILE)

    # Ingest invoices from directory (same behavior as before)
    if os.path.exists(INVOICES_DIR):
        for filename in os.listdir(INVOICES_DIR):
            if filename.endswith(".json"):
                filepath = os.path.join(INVOICES_DIR, filename)
                with open(filepath) as f:
                    invoice_data = json.load(f)
                rag.add_invoice(invoice_data)
    elif os.path.exists("invoice_data.json"):
        with open("invoice_data.json") as f:
            invoice_data = json.load(f)
        rag.add_invoice(invoice_data)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    _load_rag()
    yield
    # Shutdown (optional cleanup)
    # e.g., close DB connections: rag.vector_store.cur.close() / conn.close() if needed

app = FastAPI(title=APP_TITLE, version=APP_VERSION, lifespan=lifespan)

def require_api_key(x_api_key: Optional[str] = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

class QueryRequest(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION, "initialized": rag is not None}

@app.post("/reload")
def reload_invoices(x_api_key: Optional[str] = Header(None)):
    require_api_key(x_api_key)
    _load_rag()
    return {"status": "reloaded"}

@app.post("/query")
def run_query(payload: QueryRequest, x_api_key: Optional[str] = Header(None)):
    require_api_key(x_api_key)
    if rag is None:
        raise HTTPException(status_code=500, detail="RAG system not initialized")

    q = payload.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    results = rag.query(q)
    analysis = rag.analyze_results_with_llm(q, results)

    parsed_json = analysis.get("json")
    if parsed_json is None:
        # If you prefer a softer response, return summary/raw_response instead.
        raise HTTPException(status_code=502, detail="LLM did not produce parsable JSON")

    # Return ONLY the parsed JSON (clean contract for frontend)
    return JSONResponse(
            content=jsonable_encoder(parsed_json),
            media_type="application/json"
    )

if __name__ == "__main__": 
        uvicorn.run(       
                "app:app",       
                 host="0.0.0.0",       
                 port=8080,       
                 workers=1,        # reload=True,  # uncomment only for local dev   
                 )