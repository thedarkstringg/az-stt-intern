# part_a/inference.py

import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from evaluate import load as load_metric

# ── Config  
MODEL_ID   = "openai/whisper-medium" 
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
NUM_SAMPLES = 100  

# ── Load model 
print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID, torch_dtype=TORCH_DTYPE, low_cpu_mem_usage=True
).to(DEVICE)

asr = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=TORCH_DTYPE,
    device=DEVICE,
    generate_kwargs={"language": "azerbaijani"}
)

# ── Load dataset   
print("Loading dataset...")
ds = load_dataset(
    "google/fleurs",
    "az_az",
    split="test",
    trust_remote_code=True
)
ds = ds.select(range(min(NUM_SAMPLES, len(ds))))

# ── Inference  
wer_metric = load_metric("wer")
cer_metric = load_metric("cer")

results = []
print(f"Running inference on {len(ds)} samples...")

for i, sample in enumerate(ds):
    audio_array = sample["audio"]["array"]
    sr = sample["audio"]["sampling_rate"]

    
    max_samples = 30 * sr
    audio_array = audio_array[:max_samples]

    audio = {"array": audio_array, "sampling_rate": sr}
    reference = sample["transcription"].strip().lower()

    try:
        prediction = asr(audio, return_timestamps=False)["text"].strip().lower()
    except Exception as e:
        print(f"  Skipping sample {i} due to error: {e}")
        continue

    wer_score = wer_metric.compute(predictions=[prediction], references=[reference])
    cer_score = cer_metric.compute(predictions=[prediction], references=[reference])

    results.append({
        "reference":  reference,
        "prediction": prediction,
        "wer":        round(wer_score, 4),
        "cer":        round(cer_score, 4),
    })

    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(ds)} done...")

# ── Aggregate  
df = pd.DataFrame(results)
avg_wer = df["wer"].mean()
avg_cer = df["cer"].mean()

print(f"\n{'='*50}")
print(f"Average WER: {avg_wer:.2%}")
print(f"Average CER: {avg_cer:.2%}")
print(f"{'='*50}")

print("\nBest 5 samples (lowest WER):")
print(df.nsmallest(5, "wer")[["reference","prediction","wer","cer"]].to_string())

print("\nWorst 5 samples (highest WER):")
print(df.nlargest(5, "wer")[["reference","prediction","wer","cer"]].to_string())

# ── Save  
df.to_csv("results/part_a_results.csv", index=False)
print("\nResults saved to results/part_a_results.csv")