from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from datetime import datetime


# ──────────────────────────────────────────────
# Inventory Schema
# ──────────────────────────────────────────────

class ProductItem(BaseModel):
    product_name: str
    shelf_id: str
    count: int
    status: Literal["normal", "low_stock", "empty"]


class InventoryData(BaseModel):
    schema_version: str = "1.0"
    timestamp: str
    camera_id: str
    products: List[ProductItem]


# ──────────────────────────────────────────────
# Customer Behavior Schema
# ──────────────────────────────────────────────

class CustomerItem(BaseModel):
    customer_id: str
    shelf_id: str
    dwell_time_seconds: int
    interaction: Literal["none", "picked_product", "replaced_product", "interested_no_buy"]
    item_image_path: Optional[str] = None


class CustomerBehaviorData(BaseModel):
    schema_version: str = "1.0"
    timestamp: str
    camera_id: str
    customers: List[CustomerItem]


# ──────────────────────────────────────────────
# Promotion Schema
# ──────────────────────────────────────────────

class PromotionItem(BaseModel):
    shelf_id: str
    reason: Literal[
        "high_dwell_low_conversion",
        "low_stock_high_interest",
        "frequent_replacement"
    ]
    confidence_score: float = Field(ge=0.0, le=1.0)
    suggested_action: str


class PromotionData(BaseModel):
    schema_version: str = "1.0"
    generated_at: str
    promotions: List[PromotionItem]


class ShelfRegion(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(gt=0)
    y_max: int = Field(gt=0)
    expected_products: List[str] = Field(default_factory=list)


class ShelfConfig(BaseModel):
    shelves: List[ShelfRegion]
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
