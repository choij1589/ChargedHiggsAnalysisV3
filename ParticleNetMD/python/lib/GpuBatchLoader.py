"""
GPU-resident batch loader: collates mini-batches on the device instead of the host.

The whole (already collated) GraphDataset lives on the GPU as a few concatenated tensors
plus per-graph slice pointers. A mini-batch is assembled with index arithmetic on the GPU
(`repeat_interleave` + gather), which replaces PyG's `Batch.from_data_list` (Python loop over
Data objects), the pinned-memory copy and the host-to-device transfer.

Drop-in for the PyG DataLoader in `train_epoch` / `evaluate_model` / `ResultPersistence`:
iteration yields PyG `Batch` objects whose tensors are already on the device, `len()` is the
number of batches, and `collate_fn` / `num_workers` exist for `StepProfiler.iterate`.

No host-device synchronisation per batch: the permutation and the per-batch node/edge counts
are computed on the CPU (counts are tiny, kept as CPU copies), so output sizes are known
without a `.item()` on a GPU tensor.
"""

import math

import torch
from torch_geometric.data import Batch

# Variable-length (per-graph) tensors; every other tensor must hold one row per graph.
NODE_KEY = "x"
EDGE_KEYS = ("edge_index", "edge_attribute")
# Dict-valued metadata that PyG collates into a dict of lists; nothing downstream reads it
# from a batch, so it is not carried (any other unsupported attribute raises)
DROPPED_KEYS = ("sample_info",)


class GpuBatchLoader:
    def __init__(self, dataset, batch_size, shuffle, device):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        data, slices = dataset._data, dataset.slices
        if NODE_KEY not in slices or "edge_index" not in slices:
            raise ValueError(f"GpuBatchLoader needs '{NODE_KEY}' and 'edge_index' in the dataset")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = torch.device(device)
        # Attributes read by StepProfiler.iterate (no worker processes here)
        self.num_workers = 0
        self.collate_fn = self._collate

        self.num_graphs = len(slices[NODE_KEY]) - 1
        self._node_ptr = slices[NODE_KEY].long()
        self._edge_ptr = slices["edge_index"].long()
        self._node_cnt = self._node_ptr[1:] - self._node_ptr[:-1]
        self._edge_cnt = self._edge_ptr[1:] - self._edge_ptr[:-1]

        # Device copies of the concatenated data
        self._node_tensors = {}    # key -> [N, ...]
        self._edge_tensors = {}    # key -> tensor, graph edges along `_edge_dim[key]`
        self._edge_dim = {}
        self._graph_tensors = {}   # key -> [G, ...]
        self._list_attrs = {}      # key -> list of per-graph python objects (era, sample_info)
        for key in data.keys():
            value = data[key]
            if key in DROPPED_KEYS:
                continue
            if isinstance(value, list):
                if len(value) != self.num_graphs:
                    raise ValueError(f"list attribute '{key}' has {len(value)} entries for "
                                     f"{self.num_graphs} graphs")
                self._list_attrs[key] = value
                continue
            if not torch.is_tensor(value):
                raise ValueError(f"unsupported attribute '{key}' of type {type(value).__name__}")
            if key == NODE_KEY:
                self._node_tensors[key] = value.to(self.device)
            elif key in EDGE_KEYS:
                dim = data.__cat_dim__(key, value)
                self._edge_dim[key] = dim
                self._edge_tensors[key] = value.to(self.device)
            else:
                sizes = slices[key][1:] - slices[key][:-1]
                if not bool((sizes == 1).all()):
                    raise ValueError(f"attribute '{key}' is not per-graph (slice sizes are not "
                                     f"all 1); GpuBatchLoader supports x, edge_index/edge_attribute "
                                     f"and one-row-per-graph tensors only")
                if value.size(0) != self.num_graphs:
                    raise ValueError(f"attribute '{key}' has {value.size(0)} rows for "
                                     f"{self.num_graphs} graphs")
                self._graph_tensors[key] = value.to(self.device)

    def __len__(self):
        return math.ceil(self.num_graphs / self.batch_size)

    def __iter__(self):
        order = torch.randperm(self.num_graphs) if self.shuffle else torch.arange(self.num_graphs)
        for start in range(0, self.num_graphs, self.batch_size):
            yield self.collate_fn(order[start:start + self.batch_size])

    def _ranges(self, idx, ptr, cnt):
        """Flat gather indices (on device) for the concatenated ranges of graphs `idx`, plus the
        per-graph counts and the exclusive prefix sum (new offsets in the batch)."""
        counts = cnt[idx]
        total = int(counts.sum())            # CPU tensors: no GPU sync
        new_ptr = torch.cumsum(counts, 0) - counts
        meta = torch.stack([counts, new_ptr, ptr[idx]]).to(self.device, non_blocking=True)
        counts_d, new_ptr_d, starts_d = meta
        offset = starts_d - new_ptr_d        # source position of element i = i + offset[graph]
        flat = torch.arange(total, device=self.device) + torch.repeat_interleave(
            offset, counts_d, output_size=total)
        return flat, counts_d, new_ptr_d, total

    def _collate(self, idx):
        """Build a PyG Batch from the graphs `idx` (CPU LongTensor), entirely on the device."""
        num_graphs = idx.numel()
        node_flat, node_cnt_d, node_new_ptr, num_nodes = self._ranges(idx, self._node_ptr, self._node_cnt)
        edge_flat, edge_cnt_d, _, num_edges = self._ranges(idx, self._edge_ptr, self._edge_cnt)
        idx_d = idx.to(self.device, non_blocking=True)

        batch = Batch()
        for key, value in self._node_tensors.items():
            batch[key] = value.index_select(0, node_flat)
        for key, value in self._edge_tensors.items():
            out = value.index_select(self._edge_dim[key], edge_flat)
            if key == "edge_index":
                # Per-graph local node ids -> batch-global ids
                out = out + torch.repeat_interleave(node_new_ptr, edge_cnt_d, output_size=num_edges)
            batch[key] = out
        for key, value in self._graph_tensors.items():
            batch[key] = value.index_select(0, idx_d)
        if self._list_attrs:
            idx_list = idx.tolist()
            for key, value in self._list_attrs.items():
                batch[key] = [value[i] for i in idx_list]

        batch.batch = torch.repeat_interleave(
            torch.arange(num_graphs, device=self.device), node_cnt_d, output_size=num_nodes)
        batch.ptr = torch.cat([node_new_ptr, node_new_ptr.new_full((1,), num_nodes)])
        batch._num_graphs = num_graphs
        return batch
