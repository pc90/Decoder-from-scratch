# Custom Transformer from Scratch (PyTorch)

A lightweight decoder-only Transformer built from scratch using PyTorch and Hugging Face `tokenizers`. This repository serves as a functional proof of concept (PoC) to verify data pipelines, vocabulary building, causal masking, and validation loops.

## Core Features
- **Architecture:** Decoder-only GPT style Transformer (~25M-49M parameters depending on dataset allocation).
- **Tokenizer:** Upgraded to Hugging Face Byte Pair Encoding (BPE) with custom special tokens (`[SOS]`, `[EOS]`, `[PAD]`).
- **Dataset:** Trained on a streamlined verification subset of `roneneldan/TinyStories`.
- **Hardware Optimized:** Configured for local running with multi-threaded PyTorch DataLoaders.

## Project Structure
- `train.py` - Core training loop, dataset preparation, and validation sequence.
- `config.py` - Dynamic hyperparameters and structural constants.
- `model.py` - Multi-Head Attention, FeedForward, and LayerNorm components.
- `dataset.py` - Causal dataset padding and tokenizer interfaces.

## Credits & References
This implementation is heavily inspired by and built upon the foundational code from [Umar Jamil's](https://github.com/hkproj) deep learning guides. Huge credits to him for making complex architectural blueprints accessible!
