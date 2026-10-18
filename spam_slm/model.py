from transformers import AutoModelForSequenceClassification

from spam_slm.config import BASE_MODEL


def load_base_model(pad_token_id: int):
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.float()
    model.config.pad_token_id = pad_token_id
    return model
