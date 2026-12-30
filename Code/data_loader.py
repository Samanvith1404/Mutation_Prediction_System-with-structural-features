"""Strict loader for precomputed MutationGNN graph tensors.

The sequence/summary CSVs in this repository are not residue-level graph tensors.
This loader therefore accepts only a curated .pt/.pth graph bundle and never
fabricates labels, coordinates, structural features, or embeddings.
"""
from pathlib import Path
from typing import Iterable, List
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

REQUIRED = ("x_struct", "pos_index", "edge_index", "edge_attr",
            "contact_mask", "lineage_fingerprint", "y")
EXPECTED = {"x_struct": 37, "edge_attr": 18}


def _validate_graph(graph: Data, source: str, index: int) -> Data:
    missing = [key for key in REQUIRED if not hasattr(graph, key)]
    if missing:
        raise ValueError(f"{source}[{index}] missing fields: {missing}")
    n = graph.x_struct.size(0)
    if graph.x_struct.ndim != 2 or graph.x_struct.size(1) != EXPECTED["x_struct"]:
        raise ValueError(f"{source}[{index}]: x_struct must be [N,37]")
    if graph.pos_index.shape != (n,) or graph.contact_mask.shape != (n,) or graph.y.shape != (n,):
        raise ValueError(f"{source}[{index}]: node arrays must all have N={n} entries")
    if graph.edge_index.ndim != 2 or graph.edge_index.size(0) != 2:
        raise ValueError(f"{source}[{index}]: edge_index must be [2,E]")
    if graph.edge_attr.shape != (graph.edge_index.size(1), EXPECTED["edge_attr"]):
        raise ValueError(f"{source}[{index}]: edge_attr must be [E,18]")
    if graph.lineage_fingerprint.numel() != 384:
        raise ValueError(f"{source}[{index}]: lineage_fingerprint must contain 384 values")
    if graph.edge_index.numel() and (graph.edge_index.min() < 0 or graph.edge_index.max() >= n):
        raise ValueError(f"{source}[{index}]: edge index outside node range")
    if not torch.isfinite(graph.x_struct).all() or not torch.isfinite(graph.edge_attr).all():
        raise ValueError(f"{source}[{index}]: non-finite feature values")
    graph.y = graph.y.float().view(-1)
    graph.contact_mask = graph.contact_mask.float().view(-1)
    graph.pos_index = graph.pos_index.long().view(-1)
    graph.lineage_fingerprint = graph.lineage_fingerprint.float().view(-1)
    return graph


def load_graphs(path: str) -> List[Data]:
    """Load a list of PyG Data graphs from a trusted local torch bundle."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Graph bundle not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older PyTorch
        payload = torch.load(path, map_location="cpu")
    graphs = payload.get("graphs") if isinstance(payload, dict) else payload
    if not isinstance(graphs, (list, tuple)) or not graphs:
        raise ValueError("Bundle must contain a non-empty list of PyG Data graphs (or {'graphs': [...]})")
    checked = []
    for i, graph in enumerate(graphs):
        if not isinstance(graph, Data):
            raise TypeError(f"Graph {i} is {type(graph).__name__}, expected torch_geometric.data.Data")
        checked.append(_validate_graph(graph, str(path), i))
    return checked


def make_loader(graphs: Iterable[Data], batch_size: int = 128,
                shuffle: bool = False, num_workers: int = 0) -> DataLoader:
    graphs = list(graphs)
    if not graphs:
        raise ValueError("Cannot create a loader from an empty graph collection")
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
