import torch
import numpy as np

print("Hello! Your AI workbench is ready.")
print(f"Is an AI chip (GPU) available? {'Yes!' if torch.cuda.is_available() else 'No, using CPU (that is okay too!)'}")
