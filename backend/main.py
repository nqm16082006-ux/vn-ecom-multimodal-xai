"""FastAPI application entrypoint (Phase 0 scaffold)."""

from __future__ import annotations

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import HealthResponse, SamplePreset

app = FastAPI(
    title="VN E-Commerce Multimodal XAI API",
    description="API phát hiện gian lận mô tả sản phẩm và đánh giá ảo đa phương thức tiếng Việt",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_PRESETS: list[SamplePreset] = [
    SamplePreset(
        id="preset_genuine_01",
        title="Áo thun cotton 100% form rộng",
        platform="shopee",
        product_desc="Áo thun cotton 2 chiều dày dặn, đường may tỉ mỉ, đúng mô tả kích thước.",
        review_text="Vải mặc mát, đường chỉ ổn so với tầm giá, giao hàng 2 ngày.",
        rating=5,
        expected_label="genuine",
    ),
    SamplePreset(
        id="preset_misleading_01",
        title="Túi xách da thật cao cấp",
        platform="tiktok_shop",
        product_desc="Cam kết da bò thật 100%, form cứng sang trọng như ảnh studio.",
        review_text="Nhận hàng mùi nhựa nồng, da mỏng bong tróc khác hẳn ảnh quảng cáo.",
        rating=2,
        expected_label="misleading_desc",
    ),
]


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status and GPU availability."""
    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    return HealthResponse(
        status="ok",
        device=device_name,
        cuda_available=cuda_ok,
        model_loaded=False,
    )


@app.get("/api/presets", response_model=list[SamplePreset])
def list_presets() -> list[SamplePreset]:
    """Return built-in sample presets so the Web Demo works offline."""
    return SAMPLE_PRESETS
