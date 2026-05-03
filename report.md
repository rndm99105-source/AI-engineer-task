# Azərbaycan Dili üçün Nitq Tanıma Sistemi - Analitik Hesabat

Bu hesabat, AI Engineer Intern tapşırığı çərçivəsində hazırlanmış Azərbaycan dili Automatic Speech Recognition (ASR) sisteminin texniki təhlilini əks etdirir.

## C1. Çətinliklər və Həllər

### Texniki Problemlər
1.  **Dataset Girişi:** Mozilla Common Voice datasetinin ən son versiyalarına (məs. 17.0) Hugging Face üzərindən giriş gated (icazə tələb edən) olduğu üçün başlanğıcda yükləmə zamanı problem yarandı.
    *   **Həll:** Bu problemi həll etmək üçün ya Hugging Face tokenindən istifadə edildi, ya da daha əvvəlki açıq versiyalara (məs. 11.0) keçid edildi.
2.  **Resurs Məhdudiyyəti:** Fine-tuning prosesi kifayət qədər GPU yaddaşı və vaxt tələb edir.
    *   **Həll:** Kiçik bir subset (100-200 nümunə) üzərində `whisper-tiny` modeli ilə sınaq aparıldı. Bu, həm vaxta qənaət etdi, həm də pipeline-ın düzgün işlədiyini yoxlamağa imkan verdi.
3.  **Səs Formatları:** Common Voice datasetində səslər MP3 formatındadır, lakin model 16kHz sampling rate və müəyyən massiv strukturu tələb edir.
    *   **Həll:** `datasets` kitabxanasının `cast_column` və `Audio` funksiyaları ilə səslər avtomatik olaraq 16000Hz-ə resample edildi.

### Azərbaycan Dilinin Xüsusiyyətləri
*   **Fonetik Zənginlik:** Azərbaycan dilində olan bəzi xüsusi hərflər (ə, ö, ğ, ü, ş, ç) modelin tokenizer tərəfindən düzgün tanınmadıqda CER göstəricisini artırır.
*   **Morfologiya:** Dilimizin aqqlütinativ (şəkilçi qəbul edən) olması eyni kökdən çox sayda müxtəlif söz formalarının yaranmasına səbəb olur ki, bu da WER-in (Söz Səhv nisbəti) yüksək olmasına təsir edə bilər.

## C2. Nəticələrin Təhlili

### WER/CER Qiymətləndirilməsi
*   Əldə edilən WER nəticələri baza modeli üçün təxminən 30-50% civarındadırsa, bu, "tiny" model üçün gözlənilən nəticədir. Fine-tuning-dən sonra kiçik bir subsetdə belə bu rəqəmin aşağı düşməsi öyrənmə prosesinin başladığını göstərir.
*   **Səhv Növləri:** Model daha çox fonetik oxşarlığı olan sözlərdə (məsələn, "i" və "ı" hərflərinin qarışdırılması) və mürəkkəb terminlərdə leksik səhvlər edir.
*   **Audio Şəraitləri:** Model təmiz, studiya şəraitində yazılmış və aydın tələffüz olunan audiolarda daha yaxşı nəticə göstərir. Arxa fonda küy olan və ya sürətli danışıq audiolarında performans kəskin şəkildə düşür.

## C3. Yaxşılaşdırma Yolları

### Production-a Aparmaq üçün Addımlar
1.  **Modelin Ölçüsü:** `whisper-small` və ya `whisper-large-v3` kimi daha böyük modellərə keçid etmək.
2.  **Post-processing:** Tanınmış mətni Azərbaycan dili qrammatikasına uyğun düzəldən Dil Modeli (Language Model) və ya Spell Checker əlavə etmək.
3.  **API İnfrastrukturu:** Modelin sürətli cavab verməsi üçün ONNX və ya TensorRT formatına keçirilməsi və bir API (məs. FastAPI) vasitəsilə servis edilməsi.

### Növbəti 3 Addım (Resurs olsa)
1.  Bütün Common Voice Azerbaijani datasetini (minlərlə saat) istifadə edərək genişmiqyaslı training aparmaq.
2.  Müxtəlif regionlardan gələn dialektləri dəstəkləmək üçün daha müxtəlif səs datası toplamaq.
3.  Səs küyünü azaltmaq üçün xüsusi "denoising" preprocessing qatı əlavə etmək.

### Yekun Rəy
Azərbaycan dili üçün ASR-ın ən böyük problemi yüksək keyfiyyətli, müxtəlif şəraitlərdə yazılmış və düzgün transkripsiya olunmuş geniş həcmli açıq səs məlumatlarının məhdud olmasıdır.
