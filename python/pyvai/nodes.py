"""The built-in graph nodes, re-exported from the extension module.

Base classes (`Node`, `NodeGroup`, ...) and the config types (`ActType`,
`ResidualOrder`, `RopePosType`, `RopeConfig`) stay at the top level of `pyvai`.

A new node is bound in bindings/nodes/<node>.cpp, through bindNode() and one
PYVAI_NODE_BINDING line (bindings/nodes/bind-node.h), and re-exported here
(the import list and `__all__`; tests/test_nodes.py fails if one is missing).
"""

from ._pyvai import (
    # shape / plumbing
    IdentityNode,
    GateNode,
    ReshapeNode,
    FlattenNode,
    UnflattenNode,
    ConcatNode,
    PermuteNode,
    SliceNode,
    RowSliceScatterNode,
    IndexCopyNode,
    RowGatherNode,
    ScatterReduceNode,
    TypeCastNode,
    # element-wise
    AddNode,
    MulNode,
    GatedMulNode,
    EleAffineNode,
    ActivationNode,
    # vision
    ConvolutionNode,
    SparseConv3dNode,
    MaxPool2dNode,
    AvgPool2dNode,
    NearestUpsampleNode,
    Pad2dNode,
    ResizeBilinearNode,
    # linear / normalization
    LinearNode,
    LayerNormNode,
    RmsNormNode,
    GroupNormNode,
    GroupNormChannelsLastNode,
    # transformer
    TokenEmbeddingNode,
    CyclicTableReaderNode,
    RopeNode,
    CacheManagerNode,
    AttentionNode,
    VarlenAttentionNode,
    # output heads
    ArgmaxNode,
    TopKSamplingNode,
)


__all__ = [
    "IdentityNode",
    "GateNode",
    "ReshapeNode",
    "FlattenNode",
    "UnflattenNode",
    "ConcatNode",
    "PermuteNode",
    "SliceNode",
    "RowSliceScatterNode",
    "IndexCopyNode",
    "RowGatherNode",
    "ScatterReduceNode",
    "TypeCastNode",
    "AddNode",
    "MulNode",
    "GatedMulNode",
    "EleAffineNode",
    "ActivationNode",
    "ConvolutionNode",
    "SparseConv3dNode",
    "MaxPool2dNode",
    "AvgPool2dNode",
    "NearestUpsampleNode",
    "Pad2dNode",
    "ResizeBilinearNode",
    "LinearNode",
    "LayerNormNode",
    "RmsNormNode",
    "GroupNormNode",
    "GroupNormChannelsLastNode",
    "TokenEmbeddingNode",
    "CyclicTableReaderNode",
    "RopeNode",
    "CacheManagerNode",
    "AttentionNode",
    "VarlenAttentionNode",
    "ArgmaxNode",
    "TopKSamplingNode",
]
