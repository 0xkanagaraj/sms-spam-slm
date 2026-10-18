import argparse
import json

from spam_slm.calibration import spam_probability
from spam_slm.config import ARTIFACTS_DIR
from spam_slm.inference import load_model, predict_logits


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SMS messages for spam risk (0-100).")
    parser.add_argument("messages", nargs="+")
    args = parser.parse_args()

    temperature = json.loads((ARTIFACTS_DIR / "temperature.json").read_text())["temperature"]
    tokenizer, model, device = load_model()
    logits = predict_logits(args.messages, tokenizer, model, device)

    for message, prob in zip(args.messages, spam_probability(logits, temperature)):
        print(f"{round(100 * prob):>3}  {message}")


if __name__ == "__main__":
    main()
