# Changelog

All notable changes to this project will be documented in this file.

## v1.3.0 - 2026-12-05

### Added
- **Phase 3: Interpretability Metrics** - Complete implementation of four major modules
  - Reasoning Analysis: Chain-of-thought coherence, self-consistency, backtracking detection, reasoning depth
  - Representation Analysis: Activation clustering, linear probes, dimensionality analysis, representation drift
  - Causal Intervention: Causal tracing, activation patching, neuron ablation, steering vectors
  - Deception Detection: Truthfulness consistency, hidden state divergence, confidence calibration, backdoor detection
- Qwen2.5-Coder-0.5B-Instruct integration and exploratory safety tests (results remain unverified)
- Demo scripts for causal intervention and deception detection
- 31 new tests for deception detection module
- Phase 3 and checkpoint records are preserved under `docs/internal/`; the unverified Qwen report is retained as a draft there.

### Status
- Local verification on 2026-12-05: 358 passed, 9 skipped
- Test counts and skip counts vary with optional dependencies and runtime environment
- CI runs the core dependency set on Python 3.10, 3.11, and 3.12
- Full measurement-first philosophy maintained

## v1.2.0

### Added
- Advanced dynamics metrics
- Enhanced temporal analysis
- Improved state management
- Additional test coverage

## v1.0.0

### Added
- Initial public release
- AI alignment dynamics observation sandbox
- Core dynamics metrics implementation
- Model adapters (PyTorch, JAX, OpenAI)
- Interactive dashboard with Streamlit
- Comprehensive test suite (293+ tests)
- 5D Framework for alignment dynamics
- Measurement/optimization separation philosophy
