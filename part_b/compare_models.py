import torch
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate
import pandas as pd
from tqdm import tqdm
import os

def run_evaluation(model_id, dataset, device):
    print(f"Loading model {model_id}...")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    model.to(device)

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    predictions = []
    references = []

    for data in tqdm(dataset):
        audio = data["audio"]
        reference = data["sentence"]
        
        input_features = processor(audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt").input_features
        input_features = input_features.to(device)

        predicted_ids = model.generate(input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        predictions.append(transcription)
        references.append(reference)

    wer = wer_metric.compute(predictions=predictions, references=references)
    cer = cer_metric.compute(predictions=predictions, references=references)
    
    return wer, cer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading test dataset...")
    dataset = load_dataset("mozilla-foundation/common_voice_11_0", "az", split="test", trust_remote_code=True)
    # Use a small test set for comparison
    dataset = dataset.select(range(min(50, len(dataset))))
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    # Base Model
    base_model_id = "openai/whisper-tiny"
    base_wer, base_cer = run_evaluation(base_model_id, dataset, device)

    # Fine-tuned Model
    ft_model_path = "./whisper-tiny-az"
    if os.path.exists(ft_model_path):
        ft_wer, ft_cer = run_evaluation(ft_model_path, dataset, device)
    else:
        print("Fine-tuned model not found. Skipping FT evaluation.")
        ft_wer, ft_cer = None, None

    # Comparison Table
    data = {
        "Metric": ["WER (%)", "CER (%)"],
        "Base Model": [base_wer * 100 if base_wer is not None else "N/A", 
                       base_cer * 100 if base_cer is not None else "N/A"],
        "Fine-tuned Model": [ft_wer * 100 if ft_wer is not None else "N/A", 
                             ft_cer * 100 if ft_cer is not None else "N/A"]
    }
    
    df = pd.DataFrame(data)
    print("\nComparison Results:")
    print(df)
    
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/comparison_results.csv", index=False)

if __name__ == "__main__":
    main()
