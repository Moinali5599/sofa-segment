import torch
import numpy as np

def run_inference(processed_image, model, device):
    """
    Run inference on a preprocessed image.
    """
    model.eval()
    with torch.no_grad():
        processed_image = processed_image.to(device)
        output = model(processed_image)['out']
        predicted_mask = (torch.sigmoid(output) > 0.5).float()
        predicted_mask = predicted_mask.squeeze().cpu().numpy()
    return predicted_mask
