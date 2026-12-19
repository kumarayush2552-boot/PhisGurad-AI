from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.url import router as url_router
from api.routes.email import router as email_router
from api.routes.explain import router as explain_router


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="AI Phishing Detection API",
    description=(
        "API for phishing URL and email detection "
        "using machine learning and SHAP explainability."
    ),
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)


# ============================================================
# ROUTES
# ============================================================

app.include_router(url_router)
app.include_router(email_router)
app.include_router(explain_router)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "message": "Phishing Detection API is running"
    }