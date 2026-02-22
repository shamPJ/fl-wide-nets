import torch
import torch.nn as nn

class WideNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(WideNet, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        return self.linear(x)
 