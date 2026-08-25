# TransactionFraud_GNN

TransactionFraud_GNN is a temporal graph neural network for transaction-level fraud detection. It scores each payment authorization from information available at that point in time, combining transaction features with entity history and graph context.

The model uses TGN-style memory for Card, Merchant, and Device entities together with typed relational message passing over recent card–merchant and card–device interactions. TigerGraph stores the source graph and serves the ordered event stream used for training.

The current graph contains 43,798,919 transactions spanning 2022–2024 in TigerGraph 4.2 under TransactionFraud_GNN.

Architecture

Each transaction is scored from three feature sources:

Event features — amount, location, entry mode, merchant category, and other authorization-time attributes.

Temporal memory — learned state carried by the card, merchant, and device from earlier transactions.

Relational context — recent typed neighbors whose node features are their current memory states.

The relational encoder uses PyTorch Geometric HeteroConv and TransformerConv. A shared time encoder represents elapsed time, and the final MLP combines the event, memory, and relational representations into one fraud logit.

ordered transaction stream
          │
          ├── event features ──────────────────────────────┐
          │                                                │
          ├── Card / Merchant / Device memory ────────────┤
          │                                                ├── MLP ──> fraud logit
          └── temporal neighborhood ──> relational encoder ┤
                                                           │
                                   commit current event ───┘
                                   after scoring

Memory is read before the current transaction is committed. The transaction being scored therefore cannot update its own state or enter its own temporal neighborhood.

More detail is available in docs/ARCHITECTURE.md.

Data and streaming

TigerGraph is the graph of record and the paging boundary for the training pipeline. Remote training reads the selected event window in sequence rather than materializing the full graph as a local dataset.

A bootstrap pass establishes the entity index, temporal split boundaries, and train-only feature encoder. The training pass then streams transactions, event relations, and available labels in event_seq order. Encoded pages are retained in memory for replay, so later epochs do not repeatedly query TigerGraph.

An offline Parquet snapshot is also supported for explicit cached runs, but it is not required for normal remote training.

See docs/STREAMING.md for the streaming contract and docs/CORPUS_PROFILE.md for measurements from the resident graph.

Temporal safeguards

The training path enforces the temporal boundary in code:

entity memory is read before it is updated;

sampled edges must satisfy edge_time < transaction_time;

stream order is checked across batches and page boundaries;

the feature encoder is fitted on the training window only;

label timing and other forbidden control columns are rejected before tensor construction;

causal supervision only uses labels that would have been available at the training cutoff.

These checks are part of the model contract rather than optional preprocessing. The full set of leakage controls is documented in docs/DECISIONS_LEAK_CONTROL.md.

Installation

Create the local environment:

make env

Then verify the Python environment, PyTorch/PyG installation, accelerator, TigerGraph query catalog, and TigerGraph connection:

make check

A reachable TigerGraph instance and project .env are required for live streaming. CUDA installations have additional package requirements; see docs/CUDA.md before creating the environment on an NVIDIA system.

To install or verify the GSQL query surface on an existing graph:

make install-queries
make probe

make install-queries does not run the graph schema. Schema creation and schema changes are intentionally kept outside the normal installer so a populated graph is not recreated accidentally.

Training

The default target runs the configured training job, its control, the result summary, and report generation:

make

Useful targets:

make smoke      # 30k-row live wiring check
make train      # training only
make results    # summarize existing metrics
make report     # regenerate charts from existing metrics
make help       # list supported targets and options

Run settings can be overridden through Make variables. For example:

make ARM=fused SEEDS=0,1,2
make ARGS="--hops 2 --layers 2"

Training outputs are written under artifacts/train/ by default, including metrics, checkpoints, logs, and generated reports.

Evaluation

AUC-PR is the primary metric. The current runner evaluates the GNN against a gradient-boosted reference model trained on the same event features and causal split, along with temporal baselines when those baselines contain usable ranking information.

The audited result currently safe to quote is 0.4279 AUC-PR on a 2,000,001-event window. A later fused run reached 0.8532 ± 0.0054, but that run has not completed the same leakage audit and contains stale baseline deltas. It is not treated as the project benchmark.

Current results, caveats, and audit history are maintained in docs/RESULTS.md. Results should be read from that document rather than copied from older artifacts or console output.

TigerGraph

The GSQL layer targets TigerGraph 4.2.x and provides validation, bootstrap, export, and point-in-time serving queries. The installed query catalog currently contains 33 queries and is checked against the Python registry before use.

Bulk training prefers the fused range query when available, with range and keyset readers retained as compatible fallbacks. Query behavior and installation order are documented in gsql/README.md.

Documentation

docs/ARCHITECTURE.md — model, time encoding, memory, relational message passing, and training flow

docs/RESULTS.md — measured results, audits, controls, and unresolved comparisons

docs/CORPUS_PROFILE.md — measurements from the TigerGraph corpus

docs/STREAMING.md — remote paging, replay, temporal neighbors, and memory cost

docs/INSTALL_AND_EXPORT.md — TigerGraph installation and measured export behavior

docs/SCALING.md — scaling limits and sharding considerations

docs/CUDA.md — NVIDIA/PyTorch/PyG setup

docs/REFERENCES.md — research and implementation references
