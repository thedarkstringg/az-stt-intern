# part_b/finetune.py

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_dataset, DatasetDict, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from evaluate import load as load_metric

# ── Config    ────────
MODEL_ID      = "openai/whisper-small"   
LANGUAGE      = "azerbaijani"
TASK          = "transcribe"
NUM_TRAIN     = 150
NUM_VAL       = 50
NUM_TEST      = 50
OUTPUT_DIR    = "./part_b/whisper-az-finetuned"
RESULTS_DIR   = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── Load processor    
print("Loading processor and model...")
feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)

# ── Load dataset 
print("Loading dataset...")
raw = load_dataset(
    "google/fleurs",
    "az_az",
    trust_remote_code=True
)
# Take small subsets
train_ds = raw["train"].select(range(min(NUM_TRAIN, len(raw["train"]))))
val_ds   = raw["validation"].select(range(min(NUM_VAL, len(raw["validation"]))))
test_ds  = raw["test"].select(range(min(NUM_TEST, len(raw["test"]))))

# Cast audio to 16kHz
train_ds = train_ds.cast_column("audio", Audio(sampling_rate=16000))
val_ds   = val_ds.cast_column("audio", Audio(sampling_rate=16000))
test_ds  = test_ds.cast_column("audio", Audio(sampling_rate=16000))

# ── Preprocessing
def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["transcription"]).input_ids
    return batch

print("Preprocessing data...")
train_ds = train_ds.map(prepare_dataset, remove_columns=train_ds.column_names, num_proc=1)
val_ds   = val_ds.map(prepare_dataset,   remove_columns=val_ds.column_names,   num_proc=1)
test_ds  = test_ds.map(prepare_dataset,  remove_columns=test_ds.column_names,  num_proc=1)

# ── Data collator
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# ── Metrics 
wer_metric = load_metric("wer")
cer_metric = load_metric("cer")

def compute_metrics(pred):
    pred_ids   = pred.predictions
    label_ids  = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": round(wer, 4), "cer": round(cer, 4)}

# ── Model
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.generation_config.language = LANGUAGE
model.generation_config.task     = TASK
model.generation_config.forced_decoder_ids = None

# ── Training args
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,      
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,      
    learning_rate=1e-5,
    warmup_steps=50,
    max_steps=200,                      
    gradient_checkpointing=True,        
    fp16=True,                          
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    logging_steps=25,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    predict_with_generate=True,
    generation_max_length=225,
    report_to="none",                   
)

# ── Trainer 
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

# ── Train 
print("\nStarting fine-tuning...")
train_result = trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}")

# ── Plot training curves
print("\nGenerating training plots...")
log_history = trainer.state.log_history

train_steps, train_loss = [], []
eval_steps, eval_wer, eval_cer = [], [], []

for entry in log_history:
    if "loss" in entry and "eval_loss" not in entry:
        train_steps.append(entry["step"])
        train_loss.append(entry["loss"])
    if "eval_wer" in entry:
        eval_steps.append(entry["step"])
        eval_wer.append(entry["eval_wer"])
        eval_cer.append(entry["eval_cer"])

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(train_steps, train_loss, marker="o", color="steelblue")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Loss")
axes[0].grid(True)

axes[1].plot(eval_steps, eval_wer, marker="o", color="tomato")
axes[1].set_title("Validation WER per Eval Step")
axes[1].set_xlabel("Step")
axes[1].set_ylabel("WER")
axes[1].grid(True)

axes[2].plot(eval_steps, eval_cer, marker="o", color="mediumseagreen")
axes[2].set_title("Validation CER per Eval Step")
axes[2].set_xlabel("Step")
axes[2].set_ylabel("CER")
axes[2].grid(True)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/training_curves.png", dpi=150)
print(f"Plot saved to {RESULTS_DIR}/training_curves.png")

# ── Compare baseline vs fine-tuned on test set 
print("\nEvaluating fine-tuned model on test set...")
from transformers import pipeline as hf_pipeline

finetuned_asr = hf_pipeline(
    "automatic-speech-recognition",
    model=OUTPUT_DIR,
    tokenizer=tokenizer,
    feature_extractor=feature_extractor,
    device=DEVICE,
    generate_kwargs={"language": LANGUAGE}
)

baseline_asr = hf_pipeline(
    "automatic-speech-recognition",
    model=MODEL_ID,
    tokenizer=tokenizer,
    feature_extractor=feature_extractor,
    device=DEVICE,
    generate_kwargs={"language": LANGUAGE}
)

raw_test = raw["test"].select(range(NUM_TEST))
raw_test = raw_test.cast_column("audio", Audio(sampling_rate=16000))

baseline_preds, finetuned_preds, references = [], [], []

for sample in raw_test:
    audio = {
        "raw": sample["audio"]["array"][:30 * sample["audio"]["sampling_rate"]],
        "sampling_rate": sample["audio"]["sampling_rate"]
    }
    ref = sample["transcription"].strip().lower()
    references.append(ref)

    try:
        baseline_preds.append(baseline_asr(audio)["text"].strip().lower())
    except Exception as e:
        baseline_preds.append("")

    try:
        finetuned_preds.append(finetuned_asr(audio)["text"].strip().lower())
    except Exception as e:
        finetuned_preds.append("")

base_wer = wer_metric.compute(predictions=baseline_preds, references=references)
base_cer = cer_metric.compute(predictions=baseline_preds, references=references)
ft_wer   = wer_metric.compute(predictions=finetuned_preds, references=references)
ft_cer   = cer_metric.compute(predictions=finetuned_preds, references=references)

comparison = pd.DataFrame({
    "Model":    ["Baseline (whisper-small)", "Fine-tuned (whisper-small-az)"],
    "WER (%)":  [round(base_wer * 100, 2), round(ft_wer * 100, 2)],
    "CER (%)":  [round(base_cer * 100, 2), round(ft_cer * 100, 2)],
})

print("\n" + "="*50)
print(comparison.to_string(index=False))
print("="*50)

comparison.to_csv(f"{RESULTS_DIR}/part_b_comparison.csv", index=False)
print(f"Comparison saved to {RESULTS_DIR}/part_b_comparison.csv")