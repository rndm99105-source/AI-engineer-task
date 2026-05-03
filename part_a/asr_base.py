import torch
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate
import pandas as pd
from tqdm import tqdm
import os

def main():
    # 1. Dataset Preparation
    print("Loading dataset...")
    # Using a small split for demonstration. User should provide HF token for gated datasets.
    # dataset = load_dataset("mozilla-foundation/common_voice_17_0", "az", split="test", streaming=False)
    
    # For demonstration without token gating (if possible) or using a public subset
    # Here we assume the user has access or we use a small public dummy/sample if 17.0 is hard to get
    try:
        dataset = load_dataset("mozilla-foundation/common_voice_11_0", "az", split="test", trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure you have accepted the terms for Common Voice on Hugging Face and are logged in.")
        return

    # Limit to a reasonable number for Part A inference if needed, e.g., 100 samples
    dataset = dataset.select(range(min(100, len(dataset))))
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    # 2. Model Selection
    model_id = "openai/whisper-tiny" # Change to whisper-small or larger for better results
    print(f"Loading model {model_id}...")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # 3. Metrics
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    predictions = []
    references = []
    results = []

    print("Running inference...")
    for i, data in enumerate(tqdm(dataset)):
        audio = data["audio"]
        reference = data["sentence"]
        
        input_features = processor(audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt").input_features
        input_features = input_features.to(device)

        # Generate token ids
        predicted_ids = model.generate(input_features)
        
        # Decode token ids to text
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        predictions.append(transcription)
        references.append(reference)
        
        # Calculate individual sample metrics for best/worst samples
        sample_wer = wer_metric.compute(predictions=[transcription], references=[reference])
        sample_cer = cer_metric.compute(predictions=[transcription], references=[reference])
        
        results.append({
            "id": i,
            "reference": reference,
            "prediction": transcription,
            "wer": sample_wer,
            "cer": sample_cer
        })

    # Average Metrics
    avg_wer = wer_metric.compute(predictions=predictions, references=references)
    avg_cer = cer_metric.compute(predictions=predictions, references=references)

    print(f"\nAverage WER: {avg_wer * 100:.2f}%")
    print(f"Average CER: {avg_cer * 100:.2f}%")

    # 4. Save results and identify best/worst 5
    df = pd.DataFrame(results)
    df_sorted = df.sort_values(by="wer")
    
    best_5 = df_sorted.head(5)
    worst_5 = df_sorted.tail(5)

    print("\nBest 5 Examples:")
    print(best_5[["reference", "prediction", "wer"]])

    print("\nWorst 5 Examples:")
    print(worst_5[["reference", "prediction", "wer"]])

    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/base_model_results.csv", index=False)
    
    with open("results/base_metrics.txt", "w") as f:
        f.write(f"Average WER: {avg_wer * 100:.2f}%\n")
        f.write(f"Average CER: {avg_cer * 100:.2f}%\n")

if __name__ == "__main__":
    main()
