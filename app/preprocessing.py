from torchvision import transforms
from PIL import Image
import io
import torch

def preprocess_image(image_bytes):
    """
    Preprocess image bytes for model input.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # match model input
        transforms.ToTensor(),
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # add batch dimension
    return tensor
