import torch
import torch.nn.functional as F
from torch.nn import Parameter
from net.brainmsgpassing import MyMessagePassing
from torch_geometric.typing import (OptTensor)
from net.inits import uniform

class MyNNConv(MyMessagePassing):
    def __init__(self, in_channels, out_channels, nn, normalize=False, bias=True,
                 **kwargs):
        super(MyNNConv, self).__init__(aggr='add', **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        self.nn = nn

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        uniform(self.in_channels, self.bias)

    def forward(self, x, edge_index, pseudo):
        """
        The forward method starts the message passing process.
        """
        # --- THE FIX IS HERE ---
        # Explicitly provide the size of the graph to the propagate method.
        # For a standard graph, the number of source and target nodes is the same.
        num_nodes = x.size(0)
        return self.propagate(edge_index, x_j=x, pseudo=pseudo, size=(num_nodes, num_nodes))

    def message(self, x_j, pseudo):
        """
        x_j: Features of the source nodes for each edge. Shape: [num_edges, in_channels]
        pseudo: Attributes of each edge. Shape: [num_edges, num_edge_features]
        """
        # 1. Compute edge-specific weights from edge attributes.
        weight = self.nn(pseudo)
        
        # 2. Reshape weights into a batch of matrices.
        # Shape becomes: [num_edges, in_channels, out_channels]
        weight = weight.view(-1, self.in_channels, self.out_channels)

        # 3. Apply weights to the source node features (batched matrix multiplication).
        # x_j.unsqueeze(1) has shape [num_edges, 1, in_channels]
        # The result has shape [num_edges, 1, out_channels]
        # .squeeze(1) gives final shape: [num_edges, out_channels]
        return torch.matmul(x_j.unsqueeze(1), weight).squeeze(1)

    def update(self, aggr_out):
        if self.bias is not None:
            aggr_out = aggr_out + self.bias
        if self.normalize:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        return aggr_out

    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)