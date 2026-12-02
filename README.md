<!-- ********************************************************************************
Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
******************************************************************************** -->

# SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations
[![arXiv](https://img.shields.io/badge/arXiv-2512.14080-b31b1b.svg)](https://arxiv.org/abs/2512.14080) [![PyPI](https://img.shields.io/pypi/v/sonic-moe?cache=no)](https://pypi.org/project/sonic-moe/)

**SonicMoE** is a simple but blazing-fast Mixture-of-Experts (MoE) implementation optimized for NVIDIA Hopper (SM90), Blackwell datacenter (SM100, e.g. B200/B300), and Blackwell consumer (SM120, e.g. RTX 5090) GPUs. It mainly leverages [CuTeDSL](https://docs.nvidia.com/cutlass/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html) and [Triton](https://triton-lang.org/main/getting-started/tutorials/index.html) to deliver state-of-the-art performance through IO-aware optimizations. These 2 figures provide an overview of activation memory usage and training throughput on Hopper GPUs (H100) and Blackwell GPUs (B300). The current version of SonicMoE builds on the Grouped GEMM kernels from the [QuACK](https://github.com/Dao-AILab/quack/tree/main) library which is itself built on [CUTLASS](https://github.com/NVIDIA/cutlass).

![Activation Memory](https://raw.githubusercontent.com/Dao-AILab/sonic-moe/main/assets/mem.png)
![Training Throughput](https://raw.githubusercontent.com/Dao-AILab/sonic-moe/main/assets/tput.png)

## News

- 04/22/2026: We release a [blogpost](./assets/2026-04-22-sonicmoe-blackwell.md) on SonicMoE's activation memory-efficient and IO-aware design, and how we extend it to Blackwell GPUs through [QuACK](https://github.com/Dao-AILab/quack)'s software abstraction.

- 04/19/2026: we release SonicMoE with Blackwell (SM100) support, built on [QuACK](https://github.com/Dao-AILab/quack)'s Grouped GEMM kernels. 

## 🌍 Adoption

SonicMoE's kernels and memory-efficient design are used in model training, open-source frameworks, and new MoE implementations. Selected examples include direct integrations, adaptations of our kernels, and projects building on our algorithmic ideas.

| Project | Adoption | Reference |
| :--- | :--- | :--- |
| <img src="https://avatars.githubusercontent.com/u/343428479?v=4" width="24" height="24" alt="Domyn"> **EUROPA — Domyn & Fraunhofer** | Uses SonicMoE expert kernels for ~1T-parameter MoE training with TorchTitan on JUPITER. | [Technical blog](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch) |
| <img src="https://avatars.githubusercontent.com/u/129152888?v=4" width="24" height="24" alt="Moonshot AI"> **Kimi K3 — Moonshot AI** | Adopts a SonicMoE-inspired backward formulation to reduce MoE activation memory. | [Technical report](https://arxiv.org/html/2607.24653v2) |
| <img src="https://avatars.githubusercontent.com/u/177521393?v=4" width="24" height="24" alt="Trillion Labs"> **Gravity 16B — Trillion Labs** | Uses SonicMoE for model training. | [Technical blog](https://blog.trillionlabs.co/posts/sonicmoe/) |
| <img src="https://avatars.githubusercontent.com/u/25720743?v=4" width="24" height="24" alt="Hugging Face"> **[Transformers](https://github.com/huggingface/transformers)** | Provides SonicMoE as a selectable fused MoE backend through `experts_implementation="sonicmoe"`. | [Documentation](https://huggingface.co/docs/transformers/main/experts_interface#sonicmoe) |
| <img src="https://avatars.githubusercontent.com/u/357098?v=4" width="24" height="24" alt="LinkedIn"> **[Liger-Kernel](https://github.com/linkedin/Liger-Kernel)** | Adapts SonicMoE routing kernels and implements portable Triton GEMM and backward kernels inspired by our paper. | [Implementation & attribution](https://github.com/linkedin/Liger-Kernel/blob/1debe9d76138382a9e12d596533c038ce8ef0854/src/liger_kernel/ops/fused_moe_kernels.py#L1) |
| <img src="https://avatars.githubusercontent.com/u/273410076?v=4" width="24" height="24" alt="Snowflake AI Research"> **[Arctic-Platform](https://github.com/Snowflake-AI-Research/Arctic-Platform)** | Incorporates SonicMoE functional kernels, with backward adaptations for frozen expert weights. | [Implementation & attribution](https://github.com/Snowflake-AI-Research/Arctic-Platform/blob/b9062b01f98f13cf79729dc5fd7ba437c13341bd/arctic_platform/model/implementations/kernels/sonicmoe/__init__.py) |
| <img src="https://avatars.githubusercontent.com/u/210491432?v=4" width="24" height="24" alt="Marin"> **[Marin / Levanter](https://github.com/marin-community/marin)** | Adapts SonicMoE's Triton gather kernel for the Grug MoE gather/combine backend. | [Implementation & attribution](https://github.com/marin-community/marin/blob/71911a5c2e74977f18309ea38ececa51ec94027b/lib/levanter/src/levanter/grug/_moe/sonic.py#L1) |
| <img src="https://avatars.githubusercontent.com/u/148051844?v=4" width="24" height="24" alt="Prime Intellect"> **[prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** | Integrates the upstream SonicMoE package for fused BF16 expert computation. | [Documentation](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/advanced.md) |
| <img src="https://avatars.githubusercontent.com/u/167502477?v=4" width="24" height="24" alt="Axolotl"> **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) / [OPTMoE](https://github.com/axolotl-ai-cloud/optmoe)** | Integrates SonicMoE for expert computation and LoRA training; OPTMoE also incorporates an FP8 functional path from a SonicMoE fork. | [Documentation](https://docs.axolotl.ai/docs/custom_integrations.html) · [Credits](https://github.com/axolotl-ai-cloud/optmoe#credits) |
| <img src="https://avatars.githubusercontent.com/u/6154722?v=4" width="24" height="24" alt="Microsoft"> **[ArchScale](https://github.com/microsoft/ArchScale)** | Uses SonicMoE to accelerate fine-grained MoE pretraining and architecture research. | [README & acknowledgments](https://github.com/microsoft/ArchScale#acknowledgments) |
| <img src="https://avatars.githubusercontent.com/u/200554751?v=4" width="24" height="24" alt="Asteromorph"> **[AsteroMoE](https://github.com/Asteromorph-Corp/astero_moe)** | Builds on SonicMoE's gather-kernel design for Blackwell MoE kernels. | [Blog & acknowledgments](https://blog.asteromorph.com/astero-moe/#acknowledgements) |
| <img src="https://avatars.githubusercontent.com/u/125432629?v=4" width="24" height="24" alt="PFCCLab"> **[TeraMoE](https://github.com/PFCCLab/TeraMoE)** | Cites SonicMoE as a design inspiration for its cross-node expert-parallel MoE training library. | [Acknowledgment](https://github.com/PFCCLab/TeraMoE#acknowledgement) |
| <img src="https://avatars.githubusercontent.com/u/137229384?v=4" width="24" height="24" alt="Zyphra"> **[ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini)** | Uses SonicMoE in its expert execution path, including expert adapter support. | [Implementation](https://github.com/Zyphra/ZONOS3-Mini/blob/a50e14117d99181ba7f28047b451ba03ba1a09a9/servers/sgl/src/zonos3_sgl/layers/accent.py) |

## 📦 Installation

### Prerequisites

- NVIDIA Hopper GPUs (H100, H200, etc.), Blackwell datacenter GPUs (GB200, B200, B300, etc.), or Blackwell consumer GPUs (e.g. RTX 5090, SM120)
- CUDA 12.9+ (13.0+ for B300 GPUs)
- Python 3.12+ recommended
- PyTorch 2.11+ (2.12 recommended)

### Install from pip
```bash
pip install sonic-moe
```

### Install from Source

```bash
# Clone the repository
git clone https://github.com/Dao-AILab/sonic-moe.git
cd sonic-moe

# Install dependencies
pip install -r requirements.txt

# Install SonicMoE
pip install -e .
```

## 🎯 Quick Start

### Basic Usage

```python
import torch
from sonicmoe import MoE, KernelBackendMoE
from sonicmoe.enums import ActivationType

# Create MoE layer
moe = MoE(
    num_experts=128,                           # Number of experts
    num_experts_per_tok=8,                     # Top-k experts per token
    hidden_size=4096,                          # Hidden dimension
    intermediate_size=1536,                    # Expert intermediate size
    activation_function=ActivationType.SWIGLU, # SwiGLU activation
    add_bias=False,                            # Add bias to linear layers
    std=0.02,                                  # Weight initialization std
).to(device="cuda", dtype=torch.bfloat16)

# Forward pass
x = torch.randn(32768, 4096, device="cuda", dtype=torch.bfloat16)
output, aux_loss = moe(x, kernel_backend_moe=KernelBackendMoE.sonicmoe)
```

## 🧪 Testing

Run the test suite to verify correctness:

```bash
make test
```

### Example usage

- SonicMoE with TC top-K routing (softmax-over-topk, or `softmax(topk(logits))`) and interleaved weight layout format for up-proj weights
    ```bash
    python benchmarks/moe-cute.py --thiek 32768,4096,1024,128,8 --activation swiglu
    ```

- SonicMoE with Qwen3-style routing (topk-over-softmax, or `topk(softmax(logits))`) with topk probabilities renormalization and interleaved weight layout format for up-proj weights
    ```bash
    python benchmarks/moe-cute.py --thiek 32768,4096,1024,128,8 --topk_over_softmax --norm_topk_probs
    ```

- SonicMoE with token rounding routing (SwiGLU activation) and interleaved weight layout format for up-proj weights
    ```bash
    python benchmarks/moe-token-rounding.py --routing nr --thiekq 16384,4096,1024,256,8,128
    ```

- SonicMoE with concatenated weight layout format for up-proj weights

    By default, SonicMoE expects `w1` (the gated up-projection weights) in **interleaved** format: `[gate_0, up_0, gate_1, up_1, ...]`. HuggingFace models (Qwen3, Mixtral, DeepSeek, etc.) store `gate_up_proj` in **concatenated** format: `[gate_0, gate_1, ..., gate_{I-1}, up_0, up_1, ..., up_{I-1}]`.

    ```bash
    # Concatenated weight layout format with TC top-K routing
    python benchmarks/moe-cute.py --thiek 32768,4096,1024,128,8 --concat_layout
    ```


## 🤝 Contributing

We welcome contributions! Please feel free to submit issues, feature requests, or pull requests.

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use SonicMoE in your research, please cite:

```bibtex
@misc{guo2025sonicmoeacceleratingmoeio,
      title={SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations}, 
      author={Wentao Guo and Mayank Mishra and Xinle Cheng and Ion Stoica and Tri Dao},
      year={2025},
      eprint={2512.14080},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2512.14080}, 
}
```
