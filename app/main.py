from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Header
from fastapi.responses import StreamingResponse
import io
import redis.asyncio as redis
from fastapi_limiter import FastAPILimiter
from fastapi_limiter.depends import RateLimiter

from app.config import API_KEY, REDIS_URL
from app.model import model, device
from app.preprocessing import preprocess_image
from app.inference import run_inference
from app.postprocessing import postprocess_mask

app = FastAPI()

# Startup & shutdown events for Redis limiter
async def startup_event():
    redis_client = redis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True)
    await FastAPILimiter.init(redis_client)
    print("FastAPI Limiter initialized.")

async def shutdown_event():
    await FastAPILimiter.close()
    print("FastAPI Limiter closed.")

app.add_event_handler("startup", startup_event)
app.add_event_handler("shutdown", shutdown_event)

# API Key dependency
def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

@app.post("/predict", dependencies=[Depends(RateLimiter(times=5, seconds=60)), Depends(verify_api_key)])
async def predict_mask(file: UploadFile = File(...)):
    """
    Receives an image file, predicts mask, returns PNG image.
    """
    try:
        image_bytes = await file.read()
        processed_img = preprocess_image(image_bytes)
        predicted_mask_array = run_inference(processed_img, model, device)
        mask_bytes = postprocess_mask(predicted_mask_array)
        return StreamingResponse(io.BytesIO(mask_bytes), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {e}")
