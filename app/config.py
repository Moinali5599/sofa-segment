import os
from dotenv import load_dotenv

# Load .env variables
load_dotenv()

API_KEY = os.getenv("API_KEY")
REDIS_URL = os.getenv("REDIS_URL")
MODEL_PATH = os.getenv("MODEL_PATH")
FRONTEND_URL = os.getenv("FRONTEND_URL")
