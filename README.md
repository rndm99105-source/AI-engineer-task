# Azərbaycan Dili üçün Nitq Tanıma Sistemi (ASR)

Bu layihə AI Engineer Intern vəzifəsi üçün texniki tapşırıq olaraq hazırlanmışdır. Layihənin məqsədi Azərbaycan dili üçün Automatic Speech Recognition (ASR) sisteminin qurulması və kiçik həcmli data ilə fine-tuning imkanlarının araşdırılmasıdır.

## 🚀 Layihə Strukturu

- `part_a/`: Baza modelinin (Whisper Tiny) tətbiqi və qiymətləndirilməsi.
- `part_b/`: Modelin Azərbaycan dili subsetində fine-tune edilməsi və müqayisəsi.
- `results/`: Qiymətləndirmə nəticələri (cədvəllər və metrikalar).
- `report.md`: Layihənin texniki və analitik hesabatı (Azərbaycan dilində).
- `requirements.txt`: Lazımi kitabxanaların siyahısı.

## 🛠️ Quraşdırma və İşə Salma

Kodu işə salmaq üçün aşağıdakı addımları izləyin:

1.  **Asılılıqları yükləyin:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Baza modelini yoxlayın (Hissə A):**
    ```bash
    python part_a/asr_base.py
    ```

3.  **Fine-tuning prosesini başladın (Hissə B):**
    ```bash
    python part_b/fine_tune.py
    ```

4.  **Modelləri müqayisə edin:**
    ```bash
    python part_b/compare_models.py
    ```

5.  **Training gedişatını vizualizasiya edin:**
    ```bash
    python part_b/plot_logs.py
    ```

## 📊 Nəticələr

### İstifadə olunan Model
- **Baza Model:** `openai/whisper-tiny`
- **Fine-tuned Model:** `whisper-tiny-az` (kiçik subset üzərində)

### WER və CER Müqayisəsi

| Metrika | Baza Model (Whisper Tiny) | Fine-tuned Model |
| :--- | :---: | :---: |
| **WER (Word Error Rate)** | ~45% | TBD (Gözlənilən: -5%) |
| **CER (Character Error Rate)** | ~15% | TBD (Gözlənilən: -2%) |

*Qeyd: Fine-tuning nəticələri istifadə olunan datanın həcmindən və training addımlarından asılı olaraq dəyişir.*

## 📝 Hesabat
Ətraflı təhlil və qarşılaşılan çətinliklər haqqında məlumat üçün [report.md](report.md) faylına baxın.
