import torch
import torch.nn as nn

class WideNet(nn.Module):
    def __init__(self, input_dim, output_dim, width=256, depth=2, activation=nn.ReLU):
        """
        input_dim: number of input features
        output_dim: number of classes
        width: hidden layer width
        depth: number of hidden layers
        activation: activation class, e.g., nn.ReLU, nn.Tanh
        """
        super(WideNet, self).__init__()

        layers = []
        in_dim = input_dim

        # Add hidden layers
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(activation())
            in_dim = width

        # Output layer
        layers.append(nn.Linear(in_dim, output_dim))

        # Sequential model
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
 