"""
model_utils.py
Utility functions for BERT family benchmark
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODELS = {
    "BERT":       "bert-base-uncased",
    "RoBERTa":    "roberta-base",
    "DistilBERT": "distilbert-base-uncased",
    "ALBERT":     "albert-base-v2",
    "ELECTRA":    "google/electra-small-discriminator",
    "DeBERTa-v3-small":  "microsoft/deberta-v3-small",
    "ModernBERT":        "answerdotai/ModernBERT-base",
    "DeBERTa-v3-xsmall": "microsoft/deberta-v3-xsmall"
}

def load_model_and_tokenizer(model_name, num_labels=2, device=None):
    """Load any BERT family model by name"""
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Choose from: {list(MODELS.keys())}"
        )
    model_id  = MODELS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    ).to(device)
    return model, tokenizer

def count_parameters(model):
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad)

def predict(model, tokenizer, texts, device, max_length=128):
    """Run inference on a list of texts"""
    model.eval()
    inputs = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    ).to(device)
    if "token_type_ids" not in tokenizer.model_input_names:
        inputs.pop("token_type_ids", None)
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1)
    return predictions.cpu().numpy()
