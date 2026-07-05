# Formalized Chinese History

**Current Iteration:** Ralph Loop 1/25 ✅ (2026-06-16)
**Status:** Theory Import + Synthetic Validation Complete

## Quick Summary

See `results/RALPH_LOOP_1_REPORT.md` for full experimental report.

### Latest Results
| Model | γ Recovery | ρ Recovery | Time |
|-------|-----------|-----------|------|
| SSM Flat Priors | 0.0021 (off 30%) | — | 22s |
| SSM Theory Edges | **0.0030** ✅ | **0.7000** ✅ | 142s |
| Held-out Prediction | corr = 1.0 | MSE = 0.0016 | 127s |

### New Theories Integrated
- **Acemoglu & Robinson** (Nobel 2024) — Institutional quality
- **Peter Turchin** — Elite overproduction (Cliodynamics)
- **Stafford Beer** — Cybernetic feedback diversity
- **Jin Guantao** — Ultrastable structure (core)

### Next: Loop 2
- Real NLP pipeline (CTEXT API → SikuBERT)
- Multi-chain MCMC inference
- Full 5D hierarchical SSM

## Docker

### Prerequisites
- Docker Engine 24+ and Docker Compose v2
- At least 4 GB RAM allocated to Docker

### Quick Start

```bash
# Copy and edit environment variables
cp .env.example .env

# Start Neo4j
 docker compose up -d

# Verify health
 docker compose ps

# View logs
 docker compose logs -f neo4j

# Stop
 docker compose down
```

The Neo4j browser UI is available at `http://localhost:7474`.
Default credentials: `neo4j` / `changeme` (override via `.env`).

### Environment Variables

| Variable          | Default       | Description           |
|-------------------|---------------|-----------------------|
| `NEO4J_USER`      | `neo4j`       | Neo4j database user   |
| `NEO4J_PASSWORD`  | `changeme`    | Neo4j database password |
| `NEO4J_URI`       | `bolt://localhost:7687` | Neo4j Bolt connection URI |

### Persistence

Data and logs persist in Docker named volumes (`neo4j_data`, `neo4j_logs`).
To reset: `docker compose down -v`.
