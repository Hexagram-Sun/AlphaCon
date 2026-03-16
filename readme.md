## Prerequisites

- Python 3.9+
- PyTorch & Transformers & PEFT
- **Qlib**: This project relies on Microsoft's Qlib for quantitative data processing and evaluation. You MUST download and initialize the Qlib dataset (e.g., `cn_data` or `us_data`) before running the scripts.

## Usage

### 1. Training
To train the Task Module (Market Context Encoder & Diagnosis CNN) and the Action Module (LLaMA-3 LoRA adapters), run:
```bash
python train.py
```

This script handles the dual-agent PPO updates based on marginal IC contributions and portfolio-level holistic IC rewards.

### 2. Testing
To evaluate the generated alphas on out-of-sample data without any gradient updates (pure inference-time adaptation), run:
```bash
python evaluate.py
```
This script will output the out-of-sample Portfolio IC and ICIR across the testing time horizons.