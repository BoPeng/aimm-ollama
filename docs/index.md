# aimm-ollama

[Ollama](https://ollama.com), AI models that run on your own computer or server, for
[AI Marketplace Monitor](https://github.com/BoPeng/aimm-core) (aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. With this plugin a model you run yourself does the rating: no account, no API key, and
nothing about your searches leaves your network.

## Install

```bash
pip install aimm-ollama
```

Install [Ollama](https://ollama.com/download) and pull a model:

```bash
ollama pull gemma3
```

`gemma3` also reads images, so it looks at the listing's photo too. Any model `ollama list`
shows will do; a larger one rates better, a smaller one faster.

## What it provides

- [AI service](ai.md): rate listings with models on your own computer: setting up Ollama, and its options
