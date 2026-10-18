import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer

from spam_slm.config import ADAPTER_DIR, MAX_LENGTH
from spam_slm.model import load_base_model


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base = load_base_model(tokenizer.pad_token_id)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).to(device).eval()
    return tokenizer, model, device


@torch.no_grad()
def predict_logits(texts: list[str], tokenizer, model, device, batch_size: int = 32) -> np.ndarray:
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        batches.append(model(**encoded).logits.float().cpu().numpy())
    return np.concatenate(batches)
