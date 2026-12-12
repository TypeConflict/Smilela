# Smilela — Laughter in Semantic Space

Exploring the representation of laughter through acoustic features, large language models, and discriminant subspace analysis.

## Overview

Smilela is an exploratory research project investigating how laughter and speech-laugh can be computationally represented in continuous feature spaces.

Rather than treating laughter solely as a binary classification problem, this project explores whether acoustic features and AI-generated annotations can help identify a discriminative dimension associated with laughter.

## Research Questions

- Can laughter be distinguished from ordinary speech using low-level acoustic features?
- Can multimodal large language models provide proxy annotations for laughter detection?
- Can a discriminant subspace serve as a continuous representation of laughter and speech-laugh?

## Methodology

### 1. Data Preparation

The preliminary experiments use an eight-minute conversational speech pilot dataset with human laughter annotations.

Speech is segmented into utterances and aligned with manually annotated laughter events using ELAN.

### 2. LLM-based Audio Annotation

GPT-4o Audio is used to generate structured annotations for individual audio segments through function calling.

The annotations include:

- Emotion: anger, joy, sadness, fear, surprise, and neutral.
- Smile: whether the speaker is speaking with a smile.
- Laughter: whether explicit laughter is present.

These annotations are evaluated against human annotations and explored as potential proxy labels.

### 3. Acoustic Feature Extraction

Six acoustic features are extracted using openSMILE:

| Feature | Description |
|---|---|
| Spectral slope | Distribution of spectral energy |
| Spectral flux | Temporal variation in the spectrum |
| Alpha ratio | Relative energy across frequency bands |
| HNR | Harmonics-to-noise ratio |
| Jitter | Fundamental frequency perturbation |
| Shimmer | Amplitude perturbation |

### 4. Classification and Subspace Analysis

Linear Discriminant Analysis (LDA) is used to distinguish laughter from non-laughter based on the extracted acoustic features.

The learned discriminant axis is further investigated as a potential continuous representation of laughter. Principal Component Analysis (PCA) is used to explore variation in the complementary feature space.

The project also includes exploratory experiments involving emotion embeddings and GPT-4 conversational audio.

## Preliminary Results

| Experimental condition | Reported accuracy |
|---|---:|
| Acoustic LDA trained on human annotations | 86% |
| Acoustic LDA trained on AI-generated annotations, evaluated against human annotations | 81% |
| Direct GPT-4o laughter prediction | 73% |
| Majority-class baseline in the reported proxy-label comparison | 74% |

These preliminary results suggest that acoustic features may provide an informative representation of laughter, even when the classifier is trained using imperfect AI-generated annotations.

The learned discriminant axis may also offer a basis for investigating laughter as a continuous phenomenon rather than a strictly binary category.

## Repository Structure

| Directory / Notebook | Description |
|---|---|
| `ChatwGPT-4/` | Exploratory GPT-4 conversational audio experiments |
| `data/base/` | Research data directory |
| `etc/base/10.10-pilot-preproc.ipynb` | Data preprocessing |
| `etc/base/20.10-pilot-openai.ipynb` | LLM-based audio annotation |
| `etc/base/20.20-pilot-emo-analysis.ipynb` | Annotation and classification evaluation |
| `etc/base/20.22-pilot-emo-acoustic.ipynb` | Acoustic classification and subspace analysis |
| `etc/base/20.30-pilot-emo-emb.ipynb` | Emotion embedding experiments |
| `etc/base/20.32-pilot-emb-analysis.ipynb` | Embedding space analysis |

## Technologies

- Python
- OpenAI API
- openSMILE
- scikit-learn
- Polars
- NumPy
- ELAN
- Jupyter Notebook
- Matplotlib and Seaborn

## Research Status and Limitations

This repository contains exploratory research and preliminary experiments. The reported results are based on a limited pilot dataset and should not be interpreted as evidence of generalization across speakers or conversational contexts.

Further validation is required to establish the robustness and linguistic interpretability of the learned laughter representation.
