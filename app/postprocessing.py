from PIL import Image
import numpy as np
import io

def postprocess_mask(mask_array: np.ndarray):
    """
    Convert predicted mask (NumPy array) into PNG image bytes.
    """
    mask_img = Image.fromarray((mask_array * 255).astype(np.uint8), mode='L')
    buffer = io.BytesIO()
    mask_img.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.getvalue()
