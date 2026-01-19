from fastapi import FastAPI
from sqlalchemy import text as sql
from sqlalchemy.exc import SQLAlchemyError

from .router import  health_router, ingest_router
from .db.session import engine

app = FastAPI()

# -------------------------
# STARTUP DB CHECK
# -------------------------
@app.on_event("startup")
def startup_db_check():
    try:
        with engine.connect() as conn:
            conn.execute(sql("SELECT 1"))
        print("✅ Database connection verified at startup")
    except SQLAlchemyError as e:
        print("❌ Database connection failed at startup")
        raise RuntimeError("Database is not reachable") from e

# -------------------------
# ROUTERS
# -------------------------
app.include_router(health_router)
app.include_router(ingest_router)
