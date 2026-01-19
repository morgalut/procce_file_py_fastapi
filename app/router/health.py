from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text as sql

from ..db.session import get_db

router = APIRouter(tags=["health"])

@router.get("/health")
def health(db: Session = Depends(get_db)):
    db.execute(sql("SELECT 1"))
    return {"ok": True}
