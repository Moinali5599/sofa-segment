import requests
import os

API_URL = "http://localhost:8000/predict"
API_KEY = os.getenv("API_KEY")
IMAGE_PATH = "living_room_sofa.jpg"

headers = {"X-API-Key": API_KEY}

response = None
try:
    with open(IMAGE_PATH, "rb") as f:
        files = {"file": (os.path.basename(IMAGE_PATH), f, "image/jpeg")}
        response = requests.post(API_URL, headers=headers, files=files)

    response.raise_for_status()

    with open("predicted_mask.png", "wb") as f:
        f.write(response.content)

    print("API test successful! Saved as 'predicted_mask.png'")
except requests.exceptions.RequestException as e:
    print(f"API test failed: {e}")
    if response is not None:
        print(f"Response status code: {response.status_code}")
        print(f"Response body: {response.text}")
