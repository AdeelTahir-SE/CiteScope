import torch
from torch import nn
from torch_geometric.nn import GATConv

class GatOverCora(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,heads):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels,heads=heads,concat=True)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, concat=False, heads=1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        return x
