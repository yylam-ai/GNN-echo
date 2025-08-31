import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.utils import (add_self_loops, sort_edge_index,
                                   remove_self_loops)

from net.braingraphconv import MyNNConv


##########################################################################################################################
class Network(torch.nn.Module):
    def __init__(self, indim, ratio, nclass, k=8, R=200):
        '''

        :param indim: (int) node feature dimension
        :param ratio: (float) pooling ratio in (0,1)
        :param nclass: (int)  number of classes
        :param k: (int) number of communities
        :param R: (int) number of ROIs
        '''
        super(Network, self).__init__()

        self.indim = indim
        self.dim1 = 16
        self.dim2 = 32
        self.dim3 = 512
        self.dim4 = 256
        self.dim5 = 8
        self.k = k
        self.R = R
        
        edge_feature_dim = 1

        self.n1 = nn.Sequential(nn.Linear(edge_feature_dim, self.k, bias=False), nn.ReLU(), nn.Linear(self.k, self.dim1 * self.indim))
        self.conv1 = MyNNConv(self.indim, self.dim1, self.n1, normalize=False)
        self.pool1 = TopKPooling(self.dim1, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        
        self.n2 = nn.Sequential(nn.Linear(edge_feature_dim, self.k, bias=False), nn.ReLU(), nn.Linear(self.k, self.dim2 * self.dim1))
        self.conv2 = MyNNConv(self.dim1, self.dim2, self.n2, normalize=False)
        self.pool2 = TopKPooling(self.dim2, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)

        self.fc1 = torch.nn.Linear((self.dim1+self.dim2)*2, self.dim2)
        self.bn1 = torch.nn.BatchNorm1d(self.dim2)
        self.fc2 = torch.nn.Linear(self.dim2, self.dim3)
        self.bn2 = torch.nn.BatchNorm1d(self.dim3)
        self.fc3 = torch.nn.Linear(self.dim3, nclass)

    def forward(self, x, edge_index, batch, edge_attr, pos):

        # 1. First convolution. Pass `edge_attr` as the `pseudo` argument.
        #    The `pos` argument is not used by MyNNConv, so we don't pass it.
        x = self.conv1(x, edge_index, edge_attr)
        
        # 2. First pooling layer. This correctly filters all graph attributes.
        x, edge_index, edge_attr, batch, perm, score1 = self.pool1(x, edge_index, edge_attr, batch)

        # Save features from this stage for later concatenation.
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        # 3. Second convolution. Use the filtered outputs from the pooling layer.
        x = self.conv2(x, edge_index, edge_attr)
        
        # 4. Second pooling layer.
        x, edge_index, edge_attr, batch, perm, score2 = self.pool2(x, edge_index, edge_attr, batch)

        # Save features from the second stage.
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        # Concatenate features from both pooling stages.
        x = torch.cat([x1, x2], dim=1)
        
        # Fully connected layers for classification.
        x = self.bn1(F.relu(self.fc1(x)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.bn2(F.relu(self.fc2(x)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.log_softmax(self.fc3(x), dim=-1)

        # Get number of graphs for reshaping the scores
        num_graphs = batch.max().item() + 1
        
        # Access the single learnable parameter of each pooling layer programmatically.
        # This is robust to API changes in PyTorch Geometric.
        w1 = next(self.pool1.parameters())
        w2 = next(self.pool2.parameters())
        
        return x, w1, w2, torch.sigmoid(score1).view(num_graphs,-1), torch.sigmoid(score2).view(num_graphs,-1)

    def augment_adj(self, edge_index, edge_weight, num_nodes):
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight,
                                                 num_nodes=num_nodes)
        edge_index, edge_weight = sort_edge_index(edge_index, edge_weight,
                                                  num_nodes)
        edge_index, edge_weight = torch.sparse_coo_tensor(edge_index, edge_weight, edge_index,
                                         edge_weight, num_nodes, num_nodes,
                                         num_nodes)
        edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)
        return edge_index, edge_weight