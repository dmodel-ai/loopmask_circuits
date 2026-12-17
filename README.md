# LoopMask

Blog post: https://dmodel.ai/loopmask/

Code for the LoopMask algorithm from the blog post *LoopMask: Frontier Agents Find a Better Algorithm for Circuit
Discovery*.

## Contents

- `loopmask.py`: LoopMask. It trains learned masks on every node and edge, drops one node at a time and retrains the
  remaining edges, then removes edges one at a time.

Nodes are attention heads and MLP/MoE blocks; edges run from a node's output to a later node's input (a head's q, k or
v input, an MLP block's input, or the final residual stream). Everything outside a circuit is mean-ablated. Requires
PyTorch.

## Abstract

In mechanistic interpretability, circuits – small subgraphs of a model's computational graph that carry out specific
computations – explain part of a model's behavior. Current circuit-discovery methods, however, either require manual
analysis or are automated methods that cannot consistently find sparse and accurate circuits. We therefore ask whether
frontier coding agents can discover circuits on their own. We find that the strongest-performing agents converge on a
shared algorithm (44% smaller than the best automated method, Edge Pruning), which we call LoopMask: a learned mask is
applied to each node of the model, refined by repeatedly dropping a node and re-tuning the remaining edges, and the
result is the circuit. We find that the best agents outperform EAP-IG and Edge Pruning, and slightly outperform the
fixed LoopMask algorithm; thus, the agents' extra steps on top of LoopMask add a small bump. We further introduce
CircuitBench, which measures how well frontier agents can find and improve on circuit-discovery algorithms, and find
that the best score (circuit sparsity over nodes and edges, gated on circuit accuracy) rose from 0.300 to 0.615 across
2026 releases, with open-weight models trailing the frontier by one to four and a half months. Together, we conclude
that frontier agents can discover new algorithms for finding sparse, accurate circuits almost entirely on their own.
