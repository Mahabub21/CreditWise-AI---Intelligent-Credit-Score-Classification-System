# Contributing to Credit Score Classification System

We love your input! We want to make contributing to this project as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## Development Process

We use GitHub to host code, to track issues and feature requests, as well as accept pull requests.

### Pull Request Process

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. Issue that pull request!

## Code Style

- We use [Black](https://black.readthedocs.io/) for Python code formatting
- We use [flake8](https://flake8.pycqa.org/) for linting
- We use [mypy](http://mypy-lang.org/) for type checking

### Setup Development Environment

```bash
# Clone your fork
git clone https://github.com/yourusername/credit-score-classification.git
cd credit-score-classification

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install development dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=credit_score_classifier

# Run specific test file
pytest tests/test_classifier.py
```

### Code Formatting

```bash
# Format code with Black
black .

# Check with flake8
flake8 .

# Type checking with mypy
mypy credit_score_classifier/
```

## Bug Reports

We use GitHub issues to track public bugs. Report a bug by [opening a new issue](https://github.com/yourusername/credit-score-classification/issues).

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
  - Be specific!
  - Give sample code if you can
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

## Feature Requests

We welcome feature requests! Please:

1. Check if the feature has already been requested
2. Provide a clear description of the feature
3. Explain why this feature would be useful
4. Consider if this feature fits the project scope

## Coding Standards

### Python Guidelines

- Follow PEP 8 style guide
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and small
- Use type hints where appropriate

### Example Code Style

```python
def calculate_debt_to_income_ratio(
    outstanding_debt: float, 
    annual_income: float
) -> float:
    """
    Calculate debt-to-income ratio.
    
    Args:
        outstanding_debt: Total outstanding debt amount
        annual_income: Annual income amount
        
    Returns:
        Debt-to-income ratio as a percentage
        
    Raises:
        ValueError: If annual_income is zero or negative
    """
    if annual_income <= 0:
        raise ValueError("Annual income must be positive")
    
    return (outstanding_debt / annual_income) * 100
```

### Documentation

- Update README.md if you change functionality
- Add docstrings for new functions and classes
- Update type hints
- Add examples for complex functions

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- CONTRIBUTORS.md file
- Release notes for significant contributions
- Project documentation

## Questions?

Feel free to contact the maintainers or open a discussion if you have questions about contributing!

## Development Roadmap

### Current Priorities

1. **Performance Optimization**: Improve model training speed
2. **Feature Engineering**: Add more sophisticated features
3. **Model Interpretability**: SHAP integration
4. **Documentation**: Comprehensive API docs

### How to Help

- **Beginners**: Look for "good-first-issue" labels
- **Data Scientists**: Help with feature engineering and model improvements
- **Software Engineers**: Work on infrastructure and API development
- **Documentation**: Help improve docs and examples

Thank you for contributing! 🎉