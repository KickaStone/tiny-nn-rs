# tiny-nn-rs

Minimal neural network library built from scratch in Rust.

## Features (v0.1)

- **Tensor**: `mat_mul`, `transpose`, `hadamard_prod`, element-wise `+` / `-` and scalar multiplication
- **Layers**: `Linear` (with He initialization) and `ReLU`
- **Functions**: row-wise `softmax`, `cross_entropy` loss, and `one_hot` encoding
- **Examples**:
  - `multi_linear`: multi-dimensional stacked linear regression
  - `mnist`: 2-layer MLP (`784 -> 64 -> 10`) reaching **~96.5%** test accuracy in 5 epochs

## Quick Start

```bash
# Run unit tests
cargo test

# Multi-dimensional linear example
cargo run --example multi_linear

# Train & evaluate MLP on MNIST (auto-downloads dataset to data/mnist)
cargo run --release --example mnist
```

## Roadmap

- [x] Step 1: Basic `Tensor` & MLP (MNIST)
- [ ] Step 2: Basic Transformer
- [ ] Step 3: Mini-GPT
