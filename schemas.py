from typing import Literal, Optional

from pydantic import BaseModel


class LineItem(BaseModel):
    sku: Optional[str] = None
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit: Optional[str] = None


class OrderRequest(BaseModel):
    customer: Optional[str] = None
    intents: list[Literal["order", "status", "complaint", "return", "other"]]
    line_items: list[LineItem] = []
    urgency: Literal["low", "normal", "high"]
    confidence: float