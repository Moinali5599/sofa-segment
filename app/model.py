import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50
from app.config import MODEL_PATH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = deeplabv3_resnet50(pretrained=False)
model.aux_classifier = None
model.classifier[4] = nn.Conv2d(
    model.classifier[4].in_channels,
    1,
    kernel_size=(1, 1),
    stride=(1, 1)
)

state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict, strict=False)

# Set model to evaluation mode
model.eval()
model.to(device)
