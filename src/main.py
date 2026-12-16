import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from api.system import router as system_router
from core.config import API_HOST, API_PORT, APP_NAME, APP_VERSION, CORS_ORIGINS

app = FastAPI(title=APP_NAME, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "YoloBlur API"}


app.include_router(system_router)


if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)
