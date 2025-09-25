import timm
import torch
import torch.nn as nn
from torchvision.transforms import transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import os
from PIL import Image

class MaxViT_BiLSTM_WithDEM(nn.Module):
    # Initialize hybrid model combining MaxViT for RGB and CNN for DEM data.
    def __init__(self, hidden_dim=256, num_classes=2):
        super(MaxViT_BiLSTM_WithDEM, self).__init__()

        # RGB Branch (MaxViT)
        self.maxvit = timm.create_model("maxvit_tiny_tf_224", pretrained=True, num_classes=0)
        for param in self.maxvit.parameters():
            param.requires_grad = True
        self.maxvit_out_dim = 512

        # DEM Branch (Simple CNN)
        self.dem_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),  # DEMs assumed to be grayscale
            nn.ReLU(),
            nn.MaxPool2d(2),  # (1, 224, 224) → (16, 112, 112)
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # → (32, 1, 1)
            nn.Flatten()  # → (32,)
        )
        self.dem_feat_dim = 32

        # BiLSTM + FC
        self.lstm = nn.LSTM(input_size=self.maxvit_out_dim + self.dem_feat_dim,
                            hidden_size=hidden_dim,
                            num_layers=2,
                            bidirectional=True,
                            batch_first=True)

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    # Perform forward pass, combining RGB and DEM for class prediction.
    def forward(self, rgb, dem):
        rgb_feat = self.maxvit(rgb)              # (batch, 512)
        dem_feat = self.dem_cnn(dem)             # (batch, 32)

        combined = torch.cat((rgb_feat, dem_feat), dim=1)  # (batch, 544)
        combined = combined.unsqueeze(1)                   # Add sequence dim for LSTM

        lstm_out, _ = self.lstm(combined)
        lstm_out = lstm_out[:, -1, :]  # Last timestep
        output = self.fc(lstm_out)  
        return output

# Retrieve DEM file path associated with the input image.   
def get_dem_path(image_path, base_path='./archive/Bijie-landslide-dataset/'):
    img_name = os.path.basename(image_path)
    dem_path1 = base_path + "non-landslide/dem/" + img_name
    dem_path2 = base_path + "landslide/dem/" + img_name

    if os.path.exists(dem_path1):
        return dem_path1, 0
    elif os.path.exists(dem_path2):
        return dem_path2, 1
    else:
        return None,None

# Define a function for inference
# Predict image class and display Grad-CAM heatmap with model.
def predict(model, image_path, device="cuda" if torch.cuda.is_available() else "cpu"):
    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Resize to match MaxViT input size
        transforms.ToTensor()
    ])

    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # (1, 3, 224, 224)

    dem, ground_truth = get_dem_path(image_path)
    print(dem,ground_truth)
    if dem is None or ground_truth is None:
        return None
    dem = Image.open(dem).convert('L')
    dem = transform(dem).unsqueeze(0)

    model.to(device)
    model.train()  # LSTM needs train mode for backward
    model.maxvit.eval()  # Freeze MaxViT part

    image = image.to(device)
    dem = dem.to(device)

    # --- Grad-CAM Hooks ---
    activations = []
    gradients = []
    target_layer = model.maxvit.stages[-1].blocks[-1]

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)

    # --- Forward pass (AFTER registering hooks!) ---
    output = model(image, dem)
    probabilities = torch.softmax(output, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()

    # --- Backward pass ---
    model.zero_grad()
    pred_score = output[0, predicted_class]
    pred_score.backward()

    # --- Grad-CAM calculation ---
    grads = gradients[0]
    acts = activations[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)

    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (224, 224))

    handle_forward.remove()
    handle_backward.remove()

    # --- Visualization ---
    img_np = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    plt.imshow(img_np)
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title("Grad-CAM Overlay")
    plt.axis('off')

    gradcam_path = os.path.basename(image_path).split(".")[0] + "_gradcam.png"
    plt.savefig("static/"+gradcam_path, bbox_inches='tight', pad_inches=0)
    plt.close()

    class_labels = ["No Landslide", "Landslide"]
    return class_labels[predicted_class], probabilities.cpu(), gradcam_path, class_labels[ground_truth]

