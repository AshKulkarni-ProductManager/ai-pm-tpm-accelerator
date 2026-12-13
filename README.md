# AI Technical Program & Product Management Portfolio

## Why I Built This Repository
Modern AI product and technical program leadership requires more than prompt writing—it demands end-to-end ownership of retrieval precision, deterministic tool guardrails, latency/COGS unit economics, and trust-calibrated UX. Each project in this repository starts with a **bare-bones v1 baseline** to expose real-world failure modes (ACL leaks, prompt injection, runaway token spend) and iterates to a **production-hardened v2 architecture**.

## Who This Portfolio Is For
- **Hiring Managers & Interviewers (Big Tech TPM, PM-Technical, AI Product Lead):** Demonstrates hands-on architectural depth, systems trade-off analysis, and working Python/TypeScript implementations.
- **AI Builders & Cross-Functional Teams:** Provides clean, dependency-light reference implementations for Hybrid RAG + reranking, hardened MCP servers, and cascade-routed chatbots.

## Core Architectural Trade-Offs Demonstrated
- **Security & Governance vs. Raw Velocity:** Pre-retrieval ACL filtering and server-side MCP caps add upfront schema/policy design, but eliminate permission leaks and financial blast radius.
- **Precision vs. Latency & COGS:** Two-stage cross-encoder reranking and cascade model routing balance sub-second P95 latency and low token spend against high-accuracy complex reasoning.
- **Trust Calibration vs. Deflection Rate:** Confidence-gated abstention (`< 0.45`) and tiered human-in-the-loop escalation trade a small slice of full automation for zero-hallucination reliability.

## How to Run the Projects Locally in VS Code
1. Clone this repository and open the root folder in **Visual Studio Code**.
2. Ensure **Python 3.10+** and **Node.js 18+** (`npx tsx`) are installed.
3. Follow the individual `README.md` inside each project directory below to run `v1` (bare-bones) vs. `v2` (optimized) side by side.

## End-to-End Projects & Interview Case Studies

- **[`projects/01-rag-reranker-pipeline/README.md`](./projects/01-rag-reranker-pipeline/README.md)** — *Project 01: RAG Pipeline — Bare-Bones Cosine Search → Hybrid BM25 + Cross-Encoder Reranker* (Bare-Bones v1 → Hybrid Fusion + Reranking + ACL Optimization)
- **[`projects/02-mcp-refund-server/README.md`](./projects/02-mcp-refund-server/README.md)** — *Project 02: MCP Refund Server — Bare-Bones Tool → Deterministic Guardrails & Idempotency* (Bare-Bones v1 → Hard Caps, Idempotency Keys & HITL Escalation)
- **[`projects/03-grounded-ai-chatbot/README.md`](./projects/03-grounded-ai-chatbot/README.md)** — *Project 03: Grounded AI Chatbot — Bare-Bones Chat Loop → Citations, Caching & Cascade Routing* (Bare-Bones v1 → Grounded Citations, Abstention UX & Model Routing)
- **[`interview-case-studies/big-tech-tpm-pmt-cases.md`](./interview-case-studies/big-tech-tpm-pmt-cases.md)** — *Post-Foundations Case Studies: Trade-Offs, Tech Implementation & Product Decisions* (Interview Prep • Big Tech TPM / PM-T Scenarios)
