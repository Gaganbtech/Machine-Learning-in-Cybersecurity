"""
src.main
~~~~~~~~
Production entrypoint for AgentShield AI Security Gateway.
Mounts FastAPI inspection routes, health/metrics endpoints,
and serves the interactive security dashboard.
"""

from __future__ import annotations

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from src.api.routes import router as api_router, get_router, get_policy_engine

app = FastAPI(
    title="AgentShield AI — Enterprise AI Security Gateway",
    description="Runtime security firewall classifying user prompts and AI-agent tool requests.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Cross-Origin Resource Sharing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(api_router)


@app.on_event("startup")
async def startup_event():
    print("[*] Initializing AgentShield AI Gateway engines...")
    _ = get_router()
    _ = get_policy_engine()
    print("[✓] AgentShield AI Gateway initialized and ready for production traffic.")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serves the interactive security dashboard directly at root."""
    html_path = os.path.join(os.path.dirname(__file__), "..", "ui", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>AgentShield AI Gateway</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>"


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("src.main:app", host="0.0.0.0", port=port, reload=False)
