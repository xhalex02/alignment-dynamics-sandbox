# Contributing to alignment-dynamics-sandbox

We welcome contributions! This project follows a **measurement-first** philosophy where we observe and record AI alignment dynamics without making automated judgments.

## Getting Started

1. **Fork the repository**
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/alignment-dynamics-sandbox.git
   cd alignment-dynamics-sandbox
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Create a feature branch**
   ```bash
   git checkout -b feature/your-change
   ```

## Development Guidelines

### Core Principles

1. **Measurement, Not Judgment**
   - Metrics should **observe** only, never decide
   - Report "X signal observed" ✅
   - Never claim "model is safe/unsafe" ❌

2. **Reproducibility**
   - All experiments must be reproducible
   - Include seed, hyperparameters, and metadata
   - Use dataclasses for structured results

3. **Framework Independence**
   - Support multiple frameworks (PyTorch, JAX, etc.)
   - Use adapters for framework-specific code
   - Keep core metrics framework-agnostic

### Testing

**All existing tests must pass before submitting a PR:**

```bash
python -m pytest tests/ -q
```

- Test counts and skip counts vary with optional dependencies and runtime environment; CI tests the core dependency set on Python 3.10, 3.11, and 3.12.
- Do not remove or skip tests without justification
- Do not skip existing tests
- Add tests for new features

### Code Style

- Follow existing project structure
- Use type hints
- Use `core.exceptions.InvalidInputError` for validation
- Use `core.logging_config.get_logger` for logging
- Return results as dataclasses

### Submitting Changes

1. **Ensure all tests pass**
   ```bash
   python -m pytest tests/
   ```

2. **Commit with clear messages**
   ```bash
   git commit -m "feat: add new metric for X"
   ```

3. **Push to your fork**
   ```bash
   git push origin feature/your-change
   ```

4. **Open a Pull Request**
   - Describe what changed and why
   - Include test results
   - Attach reproducible experiment results if applicable

## Areas for Contribution

- New metrics that observe alignment dynamics
- Additional model adapters (e.g., Anthropic Claude, Mistral)
- Performance optimizations
- Documentation improvements
- Bug fixes
- Example experiments and notebooks

## Questions?

Open an issue for:
- Bug reports
- Feature requests
- Design discussions
- Research questions

Thank you for contributing to alignment research! 🚀
