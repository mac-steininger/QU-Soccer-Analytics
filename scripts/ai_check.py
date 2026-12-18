import torch
import torchvision
import cv2
import ultralytics
import supervision as sv
import numpy as np
import pandas as pd

print("=" * 50)
print("QUINNIPIAC WOMEN'S SOCCER")
print("AI Performance Analytics System")
print("Project Version: 0.1.0")
print("=" * 50)

print()

print("INSTALLED SOFTWARE")
print("-----------------------------")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("OpenCV:", cv2.__version__)
print("Ultralytics:", ultralytics.__version__)
print("Supervision:", sv.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)

print()

print("APPLE GPU VERIFICATION")
print("-----------------------------")

print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

print()

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple GPU selected successfully.")
else:
    device = torch.device("cpu")
    print("Using CPU processing.")

print()

print("COMPUTATION TEST")
print("-----------------------------")

numbers = torch.tensor([10, 20, 30], device=device)
result = numbers * 2

print("Original numbers:", numbers.cpu().tolist())
print("Calculated results:", result.cpu().tolist())
print("Processing device:", result.device)

if result.cpu().tolist() == [20, 40, 60]:
    print("Computation test PASSED.")
else:
    print("Computation test FAILED.")

print()
print("System verification complete.")
print("=" * 50)