# FEDOT.LLM

<p align="center">
  <img src="./docs/fedot-llm.png" width="600" title="Fedot.LLM logo">
</p>

[![Acknowledgement ITMO](https://raw.githubusercontent.com/aimclub/open-source-ops/43bb283758b43d75ec1df0a6bb4ae3eb20066323/badges/ITMO_badge.svg)](https://itmo.ru/)
[![Acknowledgement NCCR](https://raw.githubusercontent.com/aimclub/open-source-ops/43bb283758b43d75ec1df0a6bb4ae3eb20066323/badges/NCCR_badge.svg)](https://actcognitive.org/)
[![Mirror](https://img.shields.io/badge/mirror-GitLab-orange)](https://gitlab.actcognitive.org/itmo-nccr-code/fedot-llm)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/aimclub/FEDOT.LLM)

FEDOT.LLM is an LLM-based prototype for next-generation AutoML. It combines the power of Large Language Models with automated machine learning techniques to enhance data analysis and pipeline building processes.

---

## EvolveAgent (Autonomous Evolution of FEDOT)

**EvolveAgent** (`fedotllm/evolve_agent/`) is an autonomous research & engineering agent that profiles [FEDOT](https://github.com/aimclub/FEDOT), discovers algorithmic improvements from scientific literature (`AutoMLRadar`: arXiv + OpenAlex) and runtime diagnostics, filters every candidate through deterministic Stage 0 + `sys.settrace` dead-code wiring gates and an independent second-family fail-closed LLM auditor (`openai/gpt-4.1-mini`), and verifies orthogonal stacks on strictly isolated same-hardware DEV runs.

### Verified Blind `TabArena-Lite` Results (`FEDOT_evolve_v1_1`, `51/51`, `3600s`, `8 CPU`, Fold 0, `0` leaks)

| FEDOT Version | Family Rank (`45` families) | Full Config Rank (`87` configs) | Elo (95% CI) | Winrate | Improvability | Valid-47 Elo (`0%` imp.) | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FEDOT_stock8990` (upstream `8990f28`) | `#39 / 45` | `#66 / 87` | `1119.1` | `34.62%` | `24.24%` | `1128.5` | `4 / 51` |
| `FEDOT_evolve-mvp-v1` (2 autonomous layers) | `#38 / 45` | `#64 / 87` | `1124.7` | `35.19%` | `22.22%` | `1117.4` | `0 / 51` |
| **`FEDOT_evolve-v1-1` (6 autonomous layers)** | **`#32 / 45` (`+7`)** | **`#50 / 87` (`+16`)** | **`1226.8` (`+107.7`)** | **`46.16%`** | **`19.49%`** | **`1225.4` (`+96.9`)** | **`0 / 51`** |

- **Same-hardware `51/51` (`v1.1` vs `MVP v1`):** `39W / 8T / 4L`, Mean **`+4.29%`** (`95% CI [+2.40%, +6.61%]`), `-3.3 min` faster (`3434s` vs `3632s`).
- **Same-hardware `31/31` (`v1.1` vs `stock-ctrl`):** `20W / 1T / 10L`, Mean **`+7.78%`** (`95% CI [+1.55%, +15.71%]`), positive across Binary (`+2.66%`), Multiclass (`+38.88%`), and Regression (`+0.42%`).
- **Non-regression & OOD:** `316/316` upstream FEDOT unit tests green; `4/4` Time Series forecasting parity (`0` errors); `8/17` independent `BeyondArena` OOD Wave 1 Mean `+3.26%`, `0` errors.

```mermaid
flowchart TD
    A["Current Champion FEDOT"] --> B["DEV-v2 Profiler (stage timings, gens, HPO valid/total)"]
    R["AutoMLRadar (arXiv + OpenAlex, zero-leakage filter)"] --> C
    M["Harness Memory + Anonymized DEV Feedback"] --> C
    B --> C["EvolveAgent Generator (DeepSeek v4.1 Flash)"]
    C --> D["Stage 0 Gate: Import, Unfit, NaN/Unseen, OOF-align, TS + sys.settrace Wiring Gate"]
    D -->|FAIL| M
    D -->|PASS| E["Fail-Closed L0 Audit (Independent Second Family: GPT-4.1-mini)"]
    E -->|BLOCK| M
    E -->|PASS| F["Orthogonal Auto-Stacker (compose non-overlapping patches)"]
    F --> G["Same-Hardware Cluster DEV-v2 Verification (1h x 16 pairs)"]
    G --> H{"Strict Promotion Gate (0 err, 0 TO, Mean >= +0.25%, IQM >= 0%)"}
    H -->|REJECT| M
    H -->|PROMOTE| I["Freeze New Champion (SHA-256) -> Next Round"]
    I -.->|"Frozen & Blind (never fed back!)"| J["Blind Exam: TabArena-Lite 51/51 + BeyondArena OOD + TS"]
```

- **Full documentation:** [fedotllm/evolve_agent/README.md](fedotllm/evolve_agent/README.md)
- **Full tables, CIs & SHA-256 manifests:** [docs/RESULTS_V1_1.md](docs/RESULTS_V1_1.md)
- **7 atomic FEDOT PR patches & descriptions:** [docs/fedot_prs/PR_INDEX_AND_DESCRIPTIONS.md](docs/fedot_prs/PR_INDEX_AND_DESCRIPTIONS.md)

```bash
# Run single EvolveAgent round (local DEV-v2 + Stage 0 + wiring gate + L0 audit)
python -u -m fedotllm.evolve_agent --run runs/evolve_demo --agent-type evolve --mode general --suite openml_v2 --fedot-root /path/to/FEDOT --fast-only-gate

# Run continuous multi-round autonomous campaign
python -u tools/evolve_campaign.py --campaign-dir runs/campaign_demo --fedot-root /path/to/FEDOT --max-rounds 4 --max-cost 8.0

# Run EvolveAgent unit tests
pytest -q tests/test_evolve_agent.py tests/test_campaign_and_wiring_gate.py tests/test_harness_self_improvement.py tests/test_mvp_resilience.py tests/test_patch_scope_and_ts.py tests/test_calibration_gold.py tests/test_tabarena_cli.py tests/test_tabarena_system.py
```

---

## ⚙️ Installation and Setup


### 📦 Basic Installation

We offer two installation methods to suit your preferences:


#### 🚀 Method 1: Using uv (Recommended)

<details>
<summary><b>📋 Step-by-step installation with uv</b></summary>

**Step 1: Install uv**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Step 2: Clone the repository**
```bash
git clone https://github.com/aimclub/FEDOT.LLM.git
cd FEDOT.LLM
```

**Step 3: Create and activate virtual environment**
```bash
uv venv --python 3.11
source .venv/bin/activate  # On Unix/macOS
# Or on Windows:
# .venv\Scripts\activate
```

**Step 4: Install dependencies**
```bash
uv sync
```

</details>

#### 🐍 Method 2: Using conda

<details>
<summary><b>📋 Step-by-step installation with conda</b></summary>

**Step 1: Create conda environment**
```bash
conda create -n FedotLLM python=3.11
conda activate FedotLLM
```

**Step 2: Clone the repository**
```bash
git clone https://github.com/aimclub/FEDOT.LLM.git
cd FEDOT.LLM
```

**Step 3: Install dependencies**
```bash
pip install -e .
```

</details>

### 🐳 Quick Start with Docker

For the fastest setup experience, use Docker with our comprehensive Makefile commands:

#### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) (version 20.10 or later)
- [Docker Compose](https://docs.docker.com/compose/install/) (version 2.0 or later)
- [Make](https://www.gnu.org/software/make/) (usually pre-installed on Unix systems)

#### Quick Launch
```bash
# Clone the repository
git clone https://github.com/aimclub/FEDOT.LLM.git
cd FEDOT.LLM

# Create your .env file with API keys (see Environment Configuration below)
cp .env.example .env  # Edit with your API keys

# Build and start all services with development features
make docker-dev-build
```

The application will be available at:
- **🌐 Streamlit Web Interface**: [http://localhost:8080](http://localhost:8080)

#### Docker Commands

| Command | Description | Use Case |
|---------|-------------|----------|
| `make docker-build` | Build Docker images | 🔨 Manual builds |
| `make docker-run` | Start services with docker-compose | 🚀 Standard startup |
| `make docker-dev` | Start development environment with watch mode | 🔄 Active development |
| `make docker-dev-build` | Build and start development environment | 🆕 First-time setup |
| `make docker-stop` | Stop all containers | ⏹️ Clean shutdown |
| `make docker-logs` | View container logs | 🔍 Debugging |
| `make docker-shell` | Access app container shell | 🐚 Interactive debugging |
| `make docker-clean` | Clean up containers and images | 🧹 Regular cleanup |

### 🔧 Environment Configuration

FEDOT.LLM requires API keys to access external services. Configure them through environment variables for seamless operation.

#### Option 1: Create `.env` file (Recommended)

Create a `.env` file in the project root:

```bash
# Required API Keys
FEDOTLLM_LLM_API_KEY=your_llm_api_key_here
FEDOTLLM_EMBEDDINGS_API_KEY=your_embeddings_api_key_here

# Optional: For tracing LLM calls with Langfuse
LANGFUSE_SECRET_KEY=your_langfuse_secret_key_here
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key_here
```

#### Option 2: Export directly

```bash
export FEDOTLLM_LLM_API_KEY=your_llm_api_key_here
export FEDOTLLM_EMBEDDINGS_API_KEY=your_embeddings_api_key_here

# Optional: For tracing LLM calls with Langfuse
export LANGFUSE_SECRET_KEY=your_langfuse_secret_key_here
export LANGFUSE_PUBLIC_KEY=your_langfuse_public_key_here
```

<div align="center">

**🎉 Congratulations! You're ready to explore FEDOT.LLM**

</div>

### 🛠️ Development with Makefile

Our Makefile provides comprehensive automation for development workflows:

#### Essential Commands

| Category | Command | Description |
|----------|---------|-------------|
| **🐳 Docker** | `make docker-dev` | Start development environment |
| | `make docker-build` | Build Docker images |
| | `make docker-clean` | Clean containers and images |
| **🧪 Testing** | `make test` | Run tests |
| | `make test-coverage` | Run tests with coverage |
| | `make test-watch` | Run tests in watch mode |
| **🔍 Quality** | `make lint` | Run linting |
| | `make format` | Format code |
| | `make quality` | Run all quality checks |
| **🚀 Apps** | `make streamlit` | Run Streamlit app locally |
| | `make jupyter` | Start Jupyter notebook |
| **🛠️ Utils** | `make install` | Install dependencies |
| | `make clean` | Clean temporary files |
| | `make help` | Show all commands |

#### Quick Development Setup
```bash
# Install dependencies and start development environment
make dev

# Run quality checks before committing
make quick-test

# Full project validation
make full-check

# Reset everything and reinstall
make reset
```

## How to Use

FEDOT.LLM provides a high-level API with simple interface through FedotAI class. It can be used to start the whole pipeline of LLM-powered dataset analysis and making predictions using FEDOT.

To use the API, follow these steps:

1. Import FedotAI class
   ```
   from fedotllm.main import FedotAI
   ```

2. Initialize the FedotAI object. The following parameters are required:

* The `task_path` parameter specifies the directory path where the competition files are located.
* The `inference` parameter chat model to be utilized. A comprehensive list of supported models and providers can be accessed via the litellm official documentation at [https://docs.litellm.ai/docs/providers](https://docs.litellm.ai/docs/providers).
* The `handlers` parameter is a list of output handlers to be utilized. It is possible to develop custom output handlers or utilize existing ones. For example, `JupyterOutput` includes handlers specifically designed for Jupyter notebooks. To subscribe to all available handlers, use the `subscribe` attribute.

To acquire predictions, use the `ask` method with a string description of the dataset and associated task in an arbitrary form.

```python
# Import necessary modules and classes
import os
from pathlib import Path

from fedotllm.data.loaders import PathDatasetLoader
from fedotllm.llm.inference import AIInference
from fedotllm.main import FedotAI
from fedotllm.output.jupyter import JupyterOutput

# Initialize the LLM model
inference = AIInference(model="openai/gpt-4o", api_key=os.getenv('FEDOTLLM_LLM_API_KEY'))

# Set the path to the dataset
# Load the dataset using PathDatasetLoader
dataset_path = Path('datasets') / 'Health_Insurance'

# Define the task description for the model
msg="""Create a model that perform this task:
Our client is an insurance company that has provided health insurance to its customers.
They are interested in whether the policyholders (customers) from last year
will also be interested in the car insurance provided by the company."""

# Initialize FedotAI with the dataset, language model, and output handlers
fedot_ai = FedotAI(
        task_path=dataset_path,
        inference=inference,
        workspace=output_path,
        handlers=JupyterOutput().subscribe
    )

# Asynchronously process the task using FedotAI
# The loop continues until the task is completed
async for _ in fedot_ai.ask(message=msg):
    continue
```

## Examples and demo

You can also use the Streamlit web interface for a more interactive experience. To run it:

```zsh
uv run python -m streamlit run fedotllm/web/streamlit-app.py
```

Funding
=======

This research is financially supported by the Foundation for
National Technology Initiative's Projects Support as a part of the roadmap
implementation for the development of the high-tech field of
Artificial Intelligence for the period up to 2030 (agreement 70-2021-00187)