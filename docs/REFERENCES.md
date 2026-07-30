# Upstream references

A catalog of the external sources TF-GNN draws on — what each one is, its link, and how it relates to the others. **Reference only.** For how these pieces are assembled into the project, see [`ARCHITECTURE.md`](ARCHITECTURE.md) (system + seams) and [`DECISIONS_DRAFT.md`](DECISIONS_DRAFT.md) (decisions, source of truth).

## In scope — code and data we build on

### TigerGraph Transaction Fraud solution kit

https://github.com/tigergraph/solution_kits/tree/main/financial_crime/transaction_fraud

The project's foundation. Graph-powered credit-card fraud detection on TigerGraph 3.x/4.x: a GSQL schema, GSQL feature-engineering queries (co-occurrence edges, WCC, PageRank, and per-transaction features), a downstream classical ML model in `./model`, and Insights JSON dashboards. We reuse its schema, its GSQL feature pipeline, and its ML model as our classical baseline.

For the authoritative, element-by-element schema and how the dataset maps onto it, see [`SCHEMA_TABFORMER_GAP.md`](SCHEMA_TABFORMER_GAP.md) and [`TABFORMER_MATRIX.md`](TABFORMER_MATRIX.md).

### IBM TabFormer dataset

https://github.com/IBM/TabFormer

Our dataset: 24M synthetic credit-card transactions, ~30K labeled fraud (~0.1%). Produced by IBM Research to demonstrate transformer-based dataset generation, and the same dataset NVIDIA used in its 2022 GNN benchmark — which is why it gives us a published reference number. We load it into the solution kit's schema (transactions-only; see the gap docs for what it does and doesn't fill).

### TigerGraph tg-gnn

https://github.com/tigergraph/tg-gnn

How we add GNN. A bridge that uses TigerGraph as the graph store and trains GNNs multi-GPU via RAPIDS `cuGraph` + `cuGraph-PyG` (PyTorch). Requires CUDA ≥ 12.8 and conda/Miniforge. Integration is metadata-driven: a Python `metadata` dict declares the vertex/edge types, per-attribute feature lists, label, split, and optional `time_attr`; tg-gnn then exports from TG and a distributed PyG script trains on the export. Ships `torchrun` example entrypoints (including a temporal-split / temporal-sampling example) and loading notes in `benchmark/Benchmark.md`.

## Methodology references — the recipe we match

### NVIDIA blog — "Optimizing Fraud Detection in Financial Services with GNNs and NVIDIA GPUs" (2022) — primary reference

https://developer.nvidia.com/blog/optimizing-fraud-detection-in-financial-services-with-graph-neural-networks-and-nvidia-gpus

The published recipe and benchmark our comparison mirrors. On transactions-only TabFormer with a minimal card ↔ merchant graph, plain XGBoost scores **0.79 AUCPR** and the same XGBoost augmented with R-GCN node embeddings scores **0.90** — the lift we benchmark against. NVIDIA's 2022 implementation was DGL + RAPIDS cuDF + Triton on DGX A100. (How we mirror it — and where we deliberately differ — is in [`DECISIONS_DRAFT.md`](DECISIONS_DRAFT.md).)

### NVIDIA blog — "Supercharging Fraud Detection in Financial Services with GNNs" (2024, updated 2025) — additional resource

https://developer.nvidia.com/blog/supercharging-fraud-detection-in-financial-services-with-graph-neural-networks/

The productized successor to the 2022 blog — NVIDIA's AI Blueprint for financial fraud detection. Same GNN-embeddings → XGBoost contract, but uses **GraphSAGE** rather than R-GCN, and publishes **no comparable AUCPR** (only a qualitative "GNN + XGBoost beats XGBoost alone"). Context, not a benchmark target: useful as confirmation that GNN → XGBoost is NVIDIA's current production recommendation, and as a reference for inference/serving if we extend past the offline benchmark.

## Reference only — Makefile ergonomics

### AWS sample-financial-fraud-detection-with-nvidia, `feature/neptune-graph-backend` branch

https://github.com/aws-samples/sample-financial-fraud-detection-with-nvidia/tree/feature/neptune-graph-backend

We do **not** use this repo's code, stack, dataset, or architecture. The only thing we look at is its root **Makefile**, as a precedent for clean one-command ergonomics. We design our own Makefile around our own stack and target names.

## Out of scope

We do not use, and are not coupled to, any AWS-specific service: CDK, SageMaker, Triton, NGC, ECR, S3, Neptune, EC2/EKS. (These appear in the AWS sample above because that's what *it* uses.) If a future workshop needs a cloud deploy, it's an additive layer, not a project constraint.

## How the references relate

- The **solution kit** is the foundation — it supplies the schema, the GSQL feature pipeline, and the classical ML baseline.
- **IBM TabFormer** is the data loaded into the kit's schema.
- **tg-gnn** sits on top of the kit's graph to add the GNN training path (cuGraph + PyG, NVIDIA GPUs).
- The **NVIDIA 2022 blog** is the methodology and benchmark we match — same dataset, same metric — so our numbers are comparable to a published result; the **2024 blog** is its productized successor, kept for context.
- The **AWS sample** contributes nothing but a Makefile-ergonomics precedent.

The plan and design that assemble these — stages, integration seams, schema-to-metadata mapping, and the Makefile surface — live in [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`DECISIONS_DRAFT.md`](DECISIONS_DRAFT.md), not here.
