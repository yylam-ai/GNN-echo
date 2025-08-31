# This file is a custom implementation of message passing.
# The error is in the scatter_add function.

import torch
from torch_geometric.utils import remove_self_loops, add_self_loops

# --- This is the custom scatter function that needs fixing ---
def scatter_add(src, index, dim, out, dim_size):
    # The official torch_geometric.utils.scatter handles this correctly.
    # This custom implementation has a bug.
    out = out.scatter_add_(dim, index, src)
    return out

# A simple reimplementation of scatter_add that has a shape bug
def scatter_add_buggy(src, index, dim, out, dim_size):
    # The `index` tensor has shape [num_edges], but `src` has shape [num_edges, num_features].
    # To make them compatible for scatter_add_, `index` must be reshaped to [num_edges, 1]
    # so it can be broadcast across the feature dimension.
    
    # --- THE FIX IS HERE ---
    # Reshape index from [N] to [N, 1]
    index = index.view(-1, 1) 
    
    # Now, expand it to match the shape of the src tensor
    index = index.expand_as(src)
    
    return out.scatter_add_(dim, index, src)


# Let's use a corrected version of the function
def scatter_add_fixed(src, index, dim, out, dim_size):
    """
    A corrected version of the scatter_add function.
    The index tensor needs to be reshaped to be broadcastable with the src tensor.
    """
    # Reshape index from [num_edges] to [num_edges, 1]
    index_reshaped = index.view(-1, 1)
    # Expand the reshaped index to match the dimensions of the source tensor
    index_expanded = index_reshaped.expand_as(src)
    # Perform the scatter operation
    return out.scatter_add_(dim, index_expanded, src)


class MyMessagePassing(torch.nn.Module):
    def __init__(self, aggr='add', flow='source_to_target'):
        super(MyMessagePassing, self).__init__()

        self.aggr = aggr
        assert self.aggr in ['add', 'mean', 'max']

        self.flow = flow
        assert self.flow in ['source_to_target', 'target_to_source']

    def __check_input__(self, edge_index, size):
        the_size = size[0]
        if self.flow == 'source_to_target':
            x_source = size[0]
            x_target = size[1]
        else:
            x_source = size[1]
            x_target = size[0]

        if edge_index.dim() != 2:
            raise ValueError("The dimensionality of edge_index is not 2")
        if edge_index.size(0) != 2:
            raise ValueError("The shape of edge_index is not [2, E]")
        if edge_index.max() >= the_size:
            raise ValueError("The max value in edge_index is larger than the number of nodes")

    def __set_size__(self, size, index, tensor):
        if isinstance(tensor, tuple) or isinstance(tensor, list):
            for item in tensor:
                self.__set_size__(size, index, item)
        else:
            if not isinstance(tensor, torch.Tensor):
                return
            if size[index] is None:
                size[index] = tensor.size(0)
            elif size[index] != tensor.size(0):
                raise ValueError(
                    (f"Encountered tensor with size {tensor.size(0)} in dimension {index}, "
                     f"but expected size {size[index]}"))

    def __collect__(self, edge_index, size, kwargs):
        i, j = (0, 1) if self.flow == 'target_to_source' else (1, 0)
        ij = (j, i)

        message_args = []
        for arg, value in kwargs.items():
            if arg[-2:] == '_i':
                tmp = value.index_select(0, edge_index[i])
                message_args.append(tmp)
            elif arg[-2:] == '_j':
                tmp = value.index_select(0, edge_index[j])
                message_args.append(tmp)
            elif arg in ['edge_index', 'size']:
                continue
            else:
                message_args.append(value)

        update_args = [kwargs[arg] for arg in self.update.__code__.co_varnames if arg in kwargs]

        return message_args, update_args

    def propagate(self, edge_index, size=None, **kwargs):
        size = [None, None] if size is None else list(size)
        self.__set_size__(size, 0, kwargs.get('x_j', None))
        self.__set_size__(size, 1, kwargs.get('x_i', None))
        self.__set_size__(size, 0, kwargs.get('x', None))
        self.__set_size__(size, 1, kwargs.get('x', None))

        # self.__check_input__(edge_index, size)

        kwargs['edge_index'] = edge_index
        kwargs['size'] = size

        message_args, update_args = self.__collect__(edge_index, size, kwargs)

        out = self.message(*message_args)

        i, j = (0, 1) if self.flow == 'target_to_source' else (1, 0)

        aggr_out = torch.zeros(size[i], out.size(1), device=out.device)

        # --- THIS IS WHERE THE FIXED FUNCTION IS CALLED ---
        aggr_out = scatter_add_fixed(out, edge_index[i], 0, aggr_out, size[i])

        aggr_out = self.update(aggr_out, *update_args)

        return aggr_out

    def message(self, x_j):  # pragma: no cover
        return x_j

    def update(self, aggr_out):  # pragma: no cover
        return aggr_out