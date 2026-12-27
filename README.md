# Heimgeist

**Build your own transformer-based language model from scratch, right on your own computer.**

Ever wondered what actually happens inside a language model? With Heimgeist you don't just read about it,
you build one. Feed it text, train your own tokenizer, design the transformer layer by layer and watch it go
from random noise to writing its first sentences. Then teach it to chat, and talk to the model you made.

No black boxes and no prior experience needed: every choice comes with a clear explanation and a sensible
default, so you can start in minutes and go as deep as your curiosity takes you.

## Getting started

Pick your system, paste the commands into a terminal, and Heimgeist opens in its own window.

### macOS

```sh
# install the tools (with Homebrew: https://brew.sh)
brew install uv node

# get Heimgeist and start it
git clone https://github.com/rumpfm/heimgeist.git
cd heimgeist/frontend && npm install && npm run build
cd ../backend && uv run heimgeist
```

### Windows

In PowerShell:

```powershell
# install the tools
winget install astral-sh.uv OpenJS.NodeJS.LTS Git.Git
# then open a new PowerShell window so the tools are found

# get Heimgeist and start it
git clone https://github.com/rumpfm/heimgeist.git
cd heimgeist\frontend
npm install
npm run build
cd ..\backend
uv run heimgeist
```

### Linux

Shown for Debian and Ubuntu; other distributions have the same packages under similar names.

```sh
# install the tools
sudo apt install git gir1.2-webkit2-4.1
curl -LsSf https://astral.sh/uv/install.sh | sh
# Node.js 22 or later: https://nodejs.org/en/download

# get Heimgeist and start it
git clone https://github.com/rumpfm/heimgeist.git
cd heimgeist/frontend && npm install && npm run build
cd ../backend && uv run heimgeist
```

The first start takes a moment while Python and PyTorch are downloaded.

## What you'll need

Heimgeist trains on your GPU when you have one: **Apple Silicon (M1 and later) GPUs** are fully supported,
as are NVIDIA GPUs with CUDA. Without a GPU it runs on the CPU, just more slowly.

| Machine | Available memory | Good for |
|---|---|---|
| **Starter**: any recent laptop, CPU only | 8 GB | Small models (a few million parameters), e.g. your first Shakespeare model |
| **Recommended**: Apple Silicon Mac or NVIDIA GPU | 16 GB (NVIDIA: 8 GB+ on the GPU) | Models up to ~30M parameters |
| **Enthusiast**: high-end Apple Silicon Mac or NVIDIA GPU | 32 GB+ (NVIDIA: 16–24 GB on the GPU) | Models of ~100M parameters and larger datasets |
| **Expert**: cloud GPU on [RunPod](https://www.runpod.io) (experimental) | 24–80 GB on the GPU | Bigger models and long runs, without tying up your own computer |

Plan for at least 25 GB of free disk space for Heimgeist, PyTorch and your first projects.

## License

[MIT](LICENSE)
