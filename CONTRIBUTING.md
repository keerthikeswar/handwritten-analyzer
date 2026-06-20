# Contributing

Thank you for improving the Handwritten Character Recognition System.

## Guidelines

- Keep pull requests focused and easy to review.
- Include screenshots for UI changes.
- Include metrics or a short evaluation note for model changes.
- Avoid committing large datasets. Use `datasets/` locally or document external sources.
- Store production-ready trained models in `saved_models/` only when repository size permits.

## Development

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run a quick syntax check before opening a pull request:

```bash
python -m py_compile app.py train_model.py utils/*.py
```
