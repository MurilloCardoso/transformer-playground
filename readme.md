<!-- @format -->

# 🧠 Transformer Encoder Study

## Overview

This repository contains a PyTorch implementation of a Transformer Encoder built from scratch. The goal is to understand attention mechanisms, Byte Pair Encoding (BPE) tokenization, and representation learning — not just to use pre-trained models but to build them.

Currently the project focuses on the encoder side, producing contextual embeddings that serve as a foundation for models like BERT, T5, and GPT.

## ⚙️ What it does

- Implements a custom Byte Pair Encoding (BPE) tokenizer to learn a vocabulary from a corpus.
- Builds a Transformer Encoder from scratch using PyTorch.
- Trains the model to learn token dependencies and contextual patterns.
- Saves the learned vocabulary and trained model for downstream use.

## 📷 Roadmap

![image.png](./image.png)

## 🧩 Capabilities (so far)

Although it does not generate text, the encoder can:

- Learn semantic relationships between tokens.
- Produce contextual embeddings useful for:
  - Text classification
  - Semantic search
  - Document clustering
  - Domain-specific embedding spaces (e.g., legal, e-commerce)

## 🔬 Próximos passos

Próxima etapa: adicionar o Decoder para transformar o projeto em um Transformer Encoder–Decoder, com foco em tradução English → Português.

Planejado:

- Encoder (entrada)
- Decoder (geração)
- Treinamento com corpora bilíngues para aprendizagem seqüência-a-seqüência

## 🧰 Tech Stack

- Language: Python
- Framework: PyTorch
- Tokenizer: Custom Byte Pair Encoding (BPE)
- Model: Transformer Encoder
- Training: corpus-level experimental training

## 🚧 Disclaimer

Repositório destinado a pesquisa e aprendizado. Não é otimizado para produção ou modelagem de larga escala. Objetivo: explorar e entender os blocos fundamentais das arquiteturas modernas de IA — implementando-os do zero.

## ✨ Vision

"The goal is not just to use models — it’s to understand them, replicate them, and ultimately build something even smarter."
