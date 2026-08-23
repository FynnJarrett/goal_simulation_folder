import torch
print(torch.__version__)          # should show +cu124 or similar suffix
print(torch.cuda.is_available())  # should be True