"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="Trạng thái dịch vụ API")
    device: str = Field(..., description="Thiết bị suy luận hiện tại (cuda hoặc cpu)")
    cuda_available: bool = Field(..., description="GPU CUDA có khả dụng hay không")
    model_loaded: bool = Field(..., description="Trọng số mô hình đã nạp hay chưa")


class SamplePreset(BaseModel):
    id: str
    title: str
    platform: str
    product_desc: str
    review_text: str
    rating: int = Field(..., ge=1, le=5)
    expected_label: str
