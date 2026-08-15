# Running on the NVIDIA box — CUDA, cuGraph, and what each actually buys

Every claim here was verified against primary sources (RAPIDS 26.06 docs, the
`rapidsai/cugraph-gnn` source on `main`, pylibcugraph docstrings, PyG release
notes) in August 2026. Nothing below has been *executed* on a CUDA machine from
this repository — this Mac has no CUDA — so the install recipe and the temporal
caveat in the cuGraph section must be validated on the box before a full-scale run.

---

## 1. Install

The conservative pin. PyG 2.8's official support window is torch 2.9–2.12 (its
wheel index tops out at `torch-2.12.0`), and cugraph-pyg 26.6.0's conda pin is
`pytorch_geometric >=2.5,<2.9`, so torch 2.12 + PyG 2.8 is the intersection both
sides test:

```bash
pip install "torch==2.12.*" --index-url https://download.pytorch.org/whl/cu126
pip install torch-geometric==2.8.0
pip install pyg_lib -f https://data.pyg.org/whl/torch-2.12.0+cu126.html
pip install cugraph-pyg-cu12 --extra-index-url=https://pypi.nvidia.com
pip install -r requirements.txt --no-deps   # the rest of this project's deps
```

Two traps, both verified:

* **PyPI hosts only ~1 KB stubs of the RAPIDS packages** (the `cugraph-pyg-cu12`
  sdist is 982 bytes). The real wheels come from `https://pypi.nvidia.com`; the
  `--extra-index-url` is mandatory, not a speed-up.
* Package names are CUDA-suffixed (`-cu12`, `-cu13`). CUDA 11 wheels are
  discontinued.

Zero-friction alternative (NVIDIA's own recommendation): the NGC PyG container
`nvcr.io/nvidia/pyg:26.03` or later — torch 2.11a, PyG 2.8.0, RAPIDS 25.10,
CUDA 13.2, Python 3.12, everything pre-paired.

Then:

```bash
PYTHONPATH=src python -m tfgnn.train.stream_run --source cached --snapshot data/snapshot --device cuda --arm fused --seeds 0,1,2
```

`--device auto` (the default) picks CUDA when present. The run manifest records
the exact GPU, torch/CUDA versions, and which RAPIDS packages were importable
(`tfgnn.accel.cugraph_capabilities`), so an artifact says truthfully which stack
produced it.

---

## 2. What CUDA accelerates here, honestly

| component | on CUDA | why |
|---|---|---|
| `TransformerConv` forward/backward, the head, the GRU | **yes, this is where the win is** | pure tensor ops; MPS already measured 1.4–3.3× over CPU at scale and CUDA widens it |
| `EventMemory` reads/writes | moves with the model, stays cheap | pure tensor ops — unlike PyG's `TGNMemory`, which is O(num_nodes) Python-dict work per step and measured 11.9× *slower* on GPU-style devices |
| `TemporalNeighborStore` sampling | stays on CPU/NumPy | O(1) ring-buffer lookups; there is nothing CSR-shaped to accelerate, and the per-batch tensors are copied to the GPU with the batch |
| **the sequential memory pass** | **not accelerated by anything** | memory at event *n* depends on event *n−1*; this is the model, not the transport |

Determinism note: CUDA scatter/softmax has run-to-run jitter under atomics.
The 3-seed protocol absorbs it; single-run deltas below ~0.01 AUC-PR are noise
on any device.

### Scaling the sequential pass

If 38.8M events × the measured ~145 s / 2M-events rate (~47 min/epoch, CPU) is
still the wall on CUDA, the literature's answers are **TGL** (VLDB '22: mailbox
+ bounded intra-batch staleness + random chunk scheduling; >1B temporal edges at
1–10 h/epoch on 4 GPUs) and **DistTGL** (SC '23: epoch/memory parallelism, a
separate daemon serializing memory ops; 10.2× throughput). Both trade bounded
staleness for parallelism — a modeling decision, not an install, and out of
scope until a single-GPU epoch is actually the binding constraint.

---

## 3. cuGraph: what it provides, and the temporal caveat that keeps our sampler

**The stack as of Aug 2026** (verified): GNN support lives in the
`rapidsai/cugraph-gnn` monorepo — `cugraph-pyg` (GraphStore,
TensorDictFeatureStore, WholeFeatureStore, NeighborLoader/LinkNeighborLoader)
plus WholeGraph (`pylibwholegraph`). **Dead:** `cugraph-ops` (last release
24.12, removed from RAPIDS at 25.02), `cugraph-dgl` (removed 25.08),
`cugraph-service` (deprecated 25.10). The fused `CuGraphSAGEConv` /
`CuGraphGATConv` / `CuGraphRGCNConv` layers still listed in PyG docs require the
dead `pylibcugraphops` and are orphaned; `cugraph_pyg.nn` was "temporarily
removed" at 25.02 and has not returned. **There was never a fused
TransformerConv.** Our conv stays stock PyG on CUDA, which is fine — it is pure
torch ops.

**Temporal sampling exists in cugraph-pyg 26.x** (`time_attr`, `input_time`,
`temporal_comparison`), but with a limitation verified in the pylibcugraph
docstring: the per-seed time is a **lower** bound — *"Edge times must be >= this
value"* — and in decreasing (backward-looking) mode *"the frontier originates at
the (currently unbound) upper end of the window."* That is: **"sample only edges
strictly before the seed" is not natively expressible in the mode that looks
backward.** The upstream tests assert shapes, never ordering semantics.

A negate-timestamps trick (store `-t`, use the *increasing* path with
`strictly_increasing`) should express our strict cutoff — but it is unvalidated,
and this project has already caught one library sampler (PyG's `<=` cutoff)
silently admitting the seed's own event. So the division of labor is:

* **per-event temporal neighborhoods: `TemporalNeighborStore`, ours** — O(1),
  bounded, strict `t < t_seed` enforced on stored timestamps, verified.
* **cuGraph-pyg: bulk, non-temporal work at full scale** — the static PII
  relations, whole-graph algorithms, any future multi-hop sampling over a
  materialized window, and WholeGraph feature storage if node features ever
  outgrow GPU memory.

If someone later wants cuGraph on the temporal path, the negate-time trick must
first be validated on GPU with an adversarial fixture (a seed with same-ms and
future edges present), exactly the way this repo validated PyG's cutoff.

---

## 4. What cannot be verified without the box

1. That the pin set above resolves cleanly (RAPIDS moves fast; the NGC container
   sidesteps this).
2. Actual throughput — the CPU measurement is 145 s per 2M-event epoch; CUDA
   should cut the conv-dominated share substantially, but the sequential share
   is untouched.
3. The negate-time temporal trick, if ever wanted.
4. CUDA nondeterminism magnitude — expect seed-level jitter, absorbed by the
   3-seed protocol.
