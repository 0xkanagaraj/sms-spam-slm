import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from spam_slm import config
from spam_slm.metrics import classification_metrics


def to_dataset(path, tokenizer) -> Dataset:
    df = pd.read_csv(path)[["text", "label"]].rename(columns={"label": "labels"})
    dataset = Dataset.from_pandas(df)
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=config.MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    return classification_metrics(labels, logits.argmax(axis=-1))


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(config.BASE_MODEL, num_labels=2)
    model.config.pad_token_id = tokenizer.pad_token_id

    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(config.ARTIFACTS_DIR / "checkpoints"),
        num_train_epochs=config.EPOCHS,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        fp16=torch.cuda.is_available(),
        seed=config.SEED,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=to_dataset(config.DATA_DIR / "train.csv", tokenizer),
        eval_dataset=to_dataset(config.DATA_DIR / "val.csv", tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)


if __name__ == "__main__":
    main()
