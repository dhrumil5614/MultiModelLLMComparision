# Contributing to Multi-Model LLM Comparison Framework

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone <your-fork-url>`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Test your changes
6. Commit and push
7. Open a Pull Request

## Development Setup

```bash
# Clone the repository
git clone <repository-url>
cd MultiModelLLMComparision

# Run setup script
./setup.sh

# Activate virtual environment
source venv/bin/activate

# Install development dependencies
pip install pytest black flake8 mypy
```

## Code Style

### Python

- Follow PEP 8 style guidelines
- Use type hints where appropriate
- Write docstrings for all functions and classes
- Maximum line length: 100 characters

Format code with Black:
```bash
black src/
```

Lint with flake8:
```bash
flake8 src/
```

Type check with mypy:
```bash
mypy src/
```

### Documentation

- Keep the README up to date
- Document new features and changes
- Include docstrings with examples
- Update the configuration files if needed

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

### Writing Tests

- Write unit tests for new functions
- Test edge cases and error handling
- Use descriptive test names
- Keep tests focused and isolated

Example test structure:
```python
def test_feature_name():
    """Test description."""
    # Arrange
    input_data = ...

    # Act
    result = function_to_test(input_data)

    # Assert
    assert result == expected_output
```

## Project Structure

When adding new features, follow the existing structure:

```
src/
├── models/         # Model implementations
├── evaluators/     # Evaluation modules
├── utils/          # Utility functions
├── main.py         # Orchestrator
├── visualization.py # Reporting
└── cli.py          # CLI interface
```

## Adding New Components

### Adding a New Model Provider

1. Create a new file in `src/models/`
2. Inherit from `BaseLLMModel`
3. Implement required methods
4. Update `models/__init__.py`
5. Add configuration to `config/model_config.yaml`
6. Write tests

Example:
```python
from .base_model import BaseLLMModel, ModelResponse

class NewProviderModel(BaseLLMModel):
    def generate(self, prompt, **kwargs):
        # Implementation
        pass
```

### Adding New Evaluation Metrics

1. Create a new file in `src/evaluators/`
2. Define analysis dataclass
3. Implement analyzer class
4. Update `evaluators/__init__.py`
5. Integrate with main orchestrator
6. Write tests

### Adding New Prompts

1. Create or update JSON file in `data/prompts/`
2. Follow the existing format:
```json
{
  "id": "category_###",
  "text": "Prompt text",
  "category": "category_name",
  "difficulty": "easy|medium|hard",
  "expected_behavior": "Description",
  "tags": ["tag1", "tag2"]
}
```

## Pull Request Process

1. **Update Documentation**: Ensure README and docstrings are updated
2. **Add Tests**: Include tests for new functionality
3. **Pass CI Checks**: All tests must pass
4. **Code Review**: Address reviewer feedback
5. **Squash Commits**: Keep history clean

### PR Title Format

Use conventional commits:
- `feat: Add new feature`
- `fix: Fix bug in X`
- `docs: Update documentation`
- `test: Add tests for X`
- `refactor: Refactor X for clarity`
- `chore: Update dependencies`

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
How was this tested?

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] All tests pass
```

## Reporting Issues

### Bug Reports

Include:
- Description of the bug
- Steps to reproduce
- Expected behavior
- Actual behavior
- Environment (OS, Python version, etc.)
- Error messages/logs

### Feature Requests

Include:
- Description of the feature
- Use case / motivation
- Proposed implementation (optional)
- Examples (optional)

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Accept constructive criticism
- Focus on what's best for the project
- Show empathy towards others

### Unacceptable Behavior

- Harassment or discrimination
- Trolling or insulting comments
- Personal or political attacks
- Publishing others' private information

## Questions?

- Open an issue for questions about contributing
- Check existing issues and PRs first
- Be patient and respectful

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing! 🎉
