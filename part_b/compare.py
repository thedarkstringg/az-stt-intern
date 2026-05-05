# part_b/compare.py - full replacement
import torch
import pandas as pd
from datasets import load_dataset, Audio
from transformers import (
    WhisperFeatureExtractor, WhisperTokenizer,
    WhisperForConditionalGeneration, WhisperProcessor
)
from evaluate import load as load_metric

LANGUAGE      = "azerbaijani"
BASE_MODEL    = "openai/whisper-small"
FINETUNED_DIR = "./part_b/whisper-az-finetuned/checkpoint-150"
NUM_TEST      = 50
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

processor = WhisperProcessor.from_pretrained(BASE_MODEL, language=LANGUAGE, task="transcribe")

def transcribe(model, audio_array, sr):
    # Truncate to 30s
    audio_array = audio_array[:30 * sr]
    inputs = processor(audio_array, sampling_rate=sr, return_tensors="pt")
    input_features = inputs.input_features.to(DEVICE)
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            language="az",
            task="transcribe",
            forced_decoder_ids=None,
        )
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip().lower()

print("Loading models...")
baseline_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(DEVICE)
finetuned_model = WhisperForConditionalGeneration.from_pretrained(FINETUNED_DIR).to(DEVICE)
baseline_model.eval()
finetuned_model.eval()

print("Loading test data...")
raw_test = load_dataset("google/fleurs", "az_az", split="test", trust_remote_code=True)
raw_test = raw_test.select(range(NUM_TEST))
raw_test = raw_test.cast_column("audio", Audio(sampling_rate=16000))

wer_metric = load_metric("wer")
cer_metric = load_metric("cer")

baseline_preds, finetuned_preds, references = [], [], []

for i, sample in enumerate(raw_test):
    arr = sample["audio"]["array"]
    sr  = sample["audio"]["sampling_rate"]
    ref = sample["transcription"].strip().lower()
    references.append(ref)

    try:
        baseline_preds.append(transcribe(baseline_model, arr, sr))
    except Exception as e:
        print(f"  Baseline error sample {i}: {e}")
        baseline_preds.append("")

    try:
        finetuned_preds.append(transcribe(finetuned_model, arr, sr))
    except Exception as e:
        print(f"  Finetuned error sample {i}: {e}")
        finetuned_preds.append("")

    if (i+1) % 10 == 0:
        print(f"  {i+1}/{NUM_TEST} done...")

base_wer = wer_metric.compute(predictions=baseline_preds, references=references)
base_cer = cer_metric.compute(predictions=baseline_preds, references=references)
ft_wer   = wer_metric.compute(predictions=finetuned_preds, references=references)
ft_cer   = cer_metric.compute(predictions=finetuned_preds, references=references)

comparison = pd.DataFrame({
    "Model":   ["Whisper Small (baseline)", "Whisper Small (fine-tuned, ckpt-150)"],
    "WER (%)": [round(base_wer * 100, 2), round(ft_wer * 100, 2)],
    "CER (%)": [round(base_cer * 100, 2), round(ft_cer * 100, 2)],
})

print("\n" + "="*50)
print(comparison.to_string(index=False))
print("="*50)

comparison.to_csv("results/part_b_comparison.csv", index=False)
print("Saved to results/part_b_comparison.csv")

# Also print a few sample predictions to verify output quality
print("\nSample predictions (first 3):")
for i in range(3):
    print(f"\nRef:      {references[i]}")
    print(f"Baseline: {baseline_preds[i]}")
    print(f"Finetuned:{finetuned_preds[i]}")