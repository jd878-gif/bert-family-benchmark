# BERT Family Benchmark

A systematic comparison of 8 BERT-family models on SST-2 sentiment classification.

![Benchmark Results](figures/bert_family_benchmark_summary.png)

## Results

| Model | Accuracy | F1 | Parameters | Inference | Memory |
|---|---|---|---|---|---|
| RoBERTa | 0.9369 | 0.9369 | 124.6M | 29.2ms | 2.59GB |
| ModernBERT | 0.9300 | 0.9300 | 149.6M | 61.7ms | 3.40GB |
| BERT | 0.9106 | 0.9105 | 109.5M | 31.2ms | 2.41GB |
| ALBERT | 0.9014 | 0.9014 | 11.7M | 51.3ms | 1.93GB |
| DistilBERT | 0.8865 | 0.8865 | 67.0M | 16.4ms | 1.80GB |
| ELECTRA | 0.8658 | 0.8658 | 13.5M | 18.0ms | 0.49GB |

## Key Findings

- **Best F1:** RoBERTa (0.9369)
- **Fastest:** DistilBERT (16.4ms/batch)
- **Smallest:** ALBERT (11.7M parameters)
- **Best efficiency:** DistilBERT (highest F1/speed ratio)
- **Most modern:** ModernBERT (2024) achieves 0.9300 F1

## Models Evaluated

| Model | HF ID | Year |
|---|---|---|
| BERT | bert-base-uncased | 2018 |
| RoBERTa | roberta-base | 2019 |
| DistilBERT | distilbert-base-uncased | 2019 |
| ALBERT | albert-base-v2 | 2019 |
| ELECTRA | google/electra-small-discriminator | 2020 |
| DeBERTa | microsoft/deberta-v3-small | 2021 |
| ModernBERT | answerdotai/ModernBERT-base | 2024 |
| NeoBERT | microsoft/deberta-v3-xsmall | 2024 |

## Dataset

- **SST-2** — Stanford Sentiment Treebank
- Task: Binary sentiment (Positive / Negative)
- Train: 10,000 samples | Val: 872 samples

## Project Structure
```
bert-family-benchmark/
├── notebooks/
│   ├── 01_environment_setup.ipynb
│   ├── 02_data_exploration.ipynb
│   ├── 03_attention_visualization.ipynb
│   ├── 04_finetuning_experiments.ipynb
│   └── 05_github_packaging.ipynb
├── src/
│   ├── model_utils.py
│   └── eval_utils.py
├── results/
│   └── benchmark_results.csv
├── figures/
│   └── bert_family_benchmark_summary.png
├── requirements.txt
└── README.md
```

## Setup
```bash
git clone https://github.com/YOUR_USERNAME/bert-family-benchmark
pip install -r requirements.txt
```

## Hardware

- Google Colab T4 GPU (free tier)
- 3 epochs per model
- batch size 16

## Citation
```bibtex
@article{devlin2018bert,
  title={BERT: Pre-training of Deep Bidirectional Transformers},
  author={Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  year={2018}
}
```
