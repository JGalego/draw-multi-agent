---
title: Draw Agents
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Turn a hand-drawn agent diagram into a CrewAI crew
hf_oauth: true
hf_oauth_scopes:
  - inference-api
---

# 🤖 Multi-Agent System Extractor & Executor

Convert hand-drawn diagrams of multi-agent systems to JSON and execute them with CrewAI.

> Adapted from [Building Multi-Agents from Paper 📝 by Hand ✍️](https://www.byhand.ai/p/building-multi-agents-from-paper)

![Draw Agents!](draw_agents.png)

## 🌟 Features

- **📸 Image Upload or Camera Capture**: Upload hand-drawn diagrams or capture them directly with your webcam
- **🔍 AI Extraction**: Use an open vision model (via Hugging Face) or GPT-4o to extract system structure from drawings
- **⚙️ Agent Execution**: Run with CrewAI on Hugging Face or OpenAI models
- **📊 Observability**: Track execution metrics and logs
- **💾 Export Data**: Download extracted JSON and execution logs

## 🚀 Quick Start

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Set up a token or API key for the provider you want

```bash
# Hugging Face (token needs the "Make calls to Inference Providers" permission)
export HF_TOKEN="hf_..."

# OpenAI
export OPENAI_API_KEY="sk-..."

# Or put either one in a .env file
echo "HF_TOKEN=hf_..." >> .env
```

### 3. Run the App

```bash
python app.py
```

The app will be available at `http://localhost:7860`

## 🤗 Deploy as a Hugging Face Space

The Space [`jgalego/draw-multi-agent`](https://huggingface.co/spaces/jgalego/draw-multi-agent) is declared in [Hugs-as-Code](https://github.com/JGalego/Hugs-as-Code) (`legacy/hf.yaml`), which creates it and sets its visibility. Its files are uploaded from this repo.

Create the Space, from a Hugs-as-Code checkout:

```bash
uv run hfm.py apply --only jgalego/draw-multi-agent
```

Upload the app, from this repo:

```bash
uvx --from huggingface_hub hf upload jgalego/draw-multi-agent . --repo-type space \
  --include app.py --include requirements.txt --include README.md \
  --include LICENSE --include draw_agents.png
```

The `--include` list keeps your `.env` and logs out of the Space.

Visitors sign in with Hugging Face (or paste a token) and pay for their own model calls. The app ignores `HF_TOKEN` and `OPENAI_API_KEY` secrets on a Space.

## 🤝 Contributing

We welcome contributions from the community!

Areas for improvement include:

- Support for more frameworks (LangGraph, LlamaIndex, AutoGen, &c.)
- Better error handling
- Enhanced observability
- Template library for common patterns
- Batch processing

## 📄 License

MIT License - feel free to use and modify!
