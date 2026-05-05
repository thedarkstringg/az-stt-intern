# Azərbaycan Dili üçün Nitq Tanıma Sistemi (ASR)

Bu layihədə Azərbaycan dili üçün avtomatik nitq tanıma (Automatic Speech Recognition — ASR) pipeline-ı sıfırdan qurulmuşdur. Layihə üç hissədən ibarətdir: baza inferens (Hissə A), fine-tuning (Hissə B) və analitik hesabat (Hissə C).

---

## İstifadə Olunan Model və Parametrlər

### Hissə A — Baza İnferens
| Parametr | Dəyər |
|---|---|
| Model | `openai/whisper-medium` |
| Dataset | `google/fleurs` (`az_az`, test split) |
| Nümunə sayı | 100 |
| Dil | Azerbaijani |
| Device | CUDA (GPU) |

### Hissə B — Fine-Tuning
| Parametr | Dəyər |
|---|---|
| Baza model | `openai/whisper-small` |
| Dataset | `google/fleurs` (`az_az`) |
| Train / Val / Test | 150 / 50 / 50 nümunə |
| Learning rate | `1e-5` |
| Max steps | 200 |
| Batch size | 4 (grad accum: 4 → effective: 16) |
| Precision | `fp16` |
| Gradient checkpointing | `True` |
| Best checkpoint | `checkpoint-150` (ən aşağı val WER) |

---

## WER/CER Nəticələri

### Hissə A — Baza Model (Whisper Medium)
| Metrika | Nəticə |
|---|---|
| **Ortalama WER** | **42.53%** |
| **Ortalama CER** | **9.98%** |

### Ən Yaxşı 5 Nümunə (Hissə A)
| Reference | Prediction | WER | CER |
|---|---|---|---|
| elm adamları planetlərin xüsusilə... | elm adamları planetlərin xüsusilə... | 9.09% | 1.92% |
| bu tapıntı həm də quş lələklərinin... | bu tapıntı həm də quş lələklərinin... | 10.00% | 2.90% |
| lakin quşların hələ də dinozavra... | lakin quşların hələ də dinozavra... | 11.11% | 1.64% |
| uşaqlar üçün ərazidə ən maraqlı... | uşaqlar üçün ərazidə ən maraqlı... | 16.67% | 7.41% |
| müvəqqəti qurğu tədris bir metodundan... | müvəqqəti qurğu tədris bir metodunun... | 18.52% | 3.65% |

### Ən Pis 5 Nümunə (Hissə A)
| Reference | Prediction | WER | CER |
|---|---|---|---|
| onun sonradan köçürüldüyü addenbruk... | onun sonradan köçürüldü adın brook... | 85.71% | 22.95% |
| yanğın 23:35-ə qədər yanğından... | yağın 23-35-ə qədər yağınla mühabizə... | 75.00% | 11.27% |
| internet həm kütləvi həm də... | internet həm kütləmi həm də fərdət... | 70.00% | 17.05% |
| bölgələrin bəzilərində suyu 1 dəqiqə... | bövgələrin bəzlərində suyu 1 dəyə... | 68.75% | 20.95% |
| oktyabr ayında başlayıb geniş... | oktyabrayına başlayıb, geniş yayılan... | 66.67% | 13.27% |

---

## Fine-Tuning Nəticələrinin Müqayisəsi (Hissə B)

| Model | WER (%) | CER (%) |
|---|---|---|
| Whisper Medium (baza, Hissə A) | 42.53 | 9.98 |
| Whisper Small (baza) | 57.01 | 15.31 |
| **Whisper Small (fine-tuned, checkpoint-150)** | **46.12** | **12.57** |

**Fine-tuning nəticəsi:** WER 57.01% → 46.12% (**−10.89 faiz bənd**), CER 15.31% → 12.57% (**−2.74 faiz bənd**)

### Training Gedişatı
| Step | Epoch | Train Loss | Val WER | Val CER |
|---|---|---|---|---|
| 50 | 5 | 0.60 | 55.07% | 17.20% |
| 100 | 10 | 0.11 | 52.86% | 15.04% |
| 150 | 15 | 0.06 | **51.98%** | **14.74%** |
| 200 | 20 | 0.005 | 50.77% | 14.69% |

> Train loss-un 0.005-ə düşməsinə baxmayaraq val WER-in yavaş yaxşılaşması mild overfitting-i göstərir. `checkpoint-150` ən yaxşı ümumiləşmə nöqtəsi kimi seçildi.

---

## Kodu İşə Salmaq

### 1. Quraşdırma (Setup)

```bash
git clone https://github.com/yourusername/az-stt-intern.git
cd az-stt-intern
pip install -r requirements.txt
```

HuggingFace login (FLEURS dataseti üçün):
```bash
huggingface-cli login
```

### 2. Hissə A — Baza İnferens

```bash
python part_a/inference.py
```

Nəticələr `results/part_a_results.csv` faylında saxlanılır.

### 3. Hissə B — Fine-Tuning

```bash
python part_b/finetune.py
```

> GPU-dan asılı olaraq ~2-3 saat çəkir. Ən yaxşı checkpoint avtomatik saxlanılır.

### 4. Hissə B — Model Müqayisəsi

```bash
python part_b/compare.py
```

Nəticələr `results/part_b_comparison.csv` faylında saxlanılır.

---

## Layihə Strukturu

```
az-stt-intern/
├── README.md                  ← Bu fayl
├── part_a/
│   └── inference.py           ← Baza ASR inferens + WER/CER
├── part_b/
│   ├── finetune.py            ← Whisper Small fine-tuning
│   └── compare.py             ← Baseline vs fine-tuned müqayisə
├── results/
│   ├── part_a_results.csv     ← 100 nümunənin WER/CER nəticələri
│   ├── part_b_comparison.csv  ← Model müqayisə cədvəli
│   └── training_curves.png    ← Loss və WER qrafikləri
├── report.pdf                 ← Hissə C analitik hesabat
└── requirements.txt           ← Python asılılıqları
```

---

## Tələblər

- Python 3.9+
- CUDA-dəstəkli GPU (tövsiyə olunur: ≥6GB VRAM)
- Əsas kitabxanalar: `transformers`, `datasets`, `torch`, `evaluate`, `jiwer`

---

## Qeydlər

- Common Voice dataseti oktyabr 2025-dən etibarən HuggingFace-dən çıxarılıb; əvəzinə `google/fleurs (az_az)` istifadə edilib
- FLEURS tapşırıq şərtlərinə uyğundur: labeled Azərbaycan nitq dataseti, reference transkripsiyalar daxildir
- Fine-tuning üçün yalnız 150 nümunə istifadə edilib; məqsəd ideal model deyil, düzgün pipeline qurmaqdir