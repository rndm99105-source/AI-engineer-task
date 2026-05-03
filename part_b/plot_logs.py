import pandas as pd
import matplotlib.pyplot as plt
import os
import json

def plot_training_logs(log_history_path, output_dir):
    if not os.path.exists(log_history_path):
        print(f"Log history not found at {log_history_path}")
        return

    with open(log_history_path, "r") as f:
        logs = json.load(f)

    train_loss = [x["loss"] for x in logs if "loss" in x]
    eval_wer = [x["eval_wer"] for x in logs if "eval_wer" in x]
    steps = [x["step"] for x in logs if "loss" in x]
    eval_steps = [x["step"] for x in logs if "eval_wer" in x]

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(steps, train_loss, label="Train Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()

    # Plot WER
    plt.subplot(1, 2, 2)
    plt.plot(eval_steps, eval_wer, label="Eval WER", color="orange")
    plt.xlabel("Steps")
    plt.ylabel("WER (%)")
    plt.title("Validation WER")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_progress.png"))
    print(f"Plot saved to {os.path.join(output_dir, 'training_progress.png')}")

if __name__ == "__main__":
    # Example usage after training
    # plot_training_logs("./whisper-tiny-az/trainer_state.json", "./results")
    pass
