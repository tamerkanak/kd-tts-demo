# KD-TTS demo: öğretmenden öğrenciye konuşma sentezi

Machine Learning and Reasoning dersi final demosu. Konu: derin öğrenmede bilgi damıtma
(knowledge distillation), uygulama alanı TTS. Model eğitimi yok: aynı tarifle (ESPnet,
LJSpeech) eğitilmiş hazır bir öğretmen–öğrenci çifti dizüstü bilgisayarda, CPU'da,
internetsiz çalıştırılıyor.

**Web sürümü:** https://tamerkanak.github.io/kd-tts-demo/ . Sekiz adımlık rehberli sayfa: beş adım bu
TTS çifti, ardından aynı fikrin iki tanınmış örneği (Whisper → Distil-Whisper, BERT → DistilBERT)
ve bir özet. Modeller tarayıcıda çalışmıyor; sesler, grafikler ve sayılar bu depodaki kodla önceden
üretildi (`docs/` klasörü, `scripts/export_site.py`, `scripts/other_pairs.py`). Kendi cümlenizi
denemek için uygulamayı aşağıdaki gibi yerelde çalıştırın.

| Rol | Model | Nasıl eğitildi | Kaynak |
|---|---|---|---|
| Öğretmen | Tacotron 2, otoregresif, 26,7 M parametre | Gerçek kayıtlarla | [espnet/kan-bayashi_ljspeech_tacotron2](https://huggingface.co/espnet/kan-bayashi_ljspeech_tacotron2) |
| Öğrenci | FastSpeech, paralel, 51,7 M | **Öğretmenin çıktılarıyla**: süreler ve mel-spektrogramlar | [espnet/kan-bayashi_ljspeech_fastspeech](https://huggingface.co/espnet/kan-bayashi_ljspeech_fastspeech) |
| Karşılaştırma | FastSpeech 2, paralel, 37,1 M | Gerçek kayıtlarla; öğretmenden yalnızca süreler | [espnet/kan-bayashi_ljspeech_fastspeech2](https://huggingface.co/espnet/kan-bayashi_ljspeech_fastspeech2) |
| Vocoder (ortak) | HiFi-GAN | | [espnet/fastspeech2_conformer_hifigan](https://huggingface.co/espnet/fastspeech2_conformer_hifigan) |
| Otomatik dinleyici | Distil-Whisper small.en, kendisi de damıtılmış bir model | | [distil-whisper/distil-small.en](https://huggingface.co/distil-whisper/distil-small.en) |

**Gerçek bir damıtma çifti olduğunun kanıtı:** öğrencinin `config.yaml` dosyasında eğitim
verisi olarak `exp/tts_train_tacotron2_.../decode_train.loss.best/tr_no_dev/durations` ve
`.../denorm/feats.scp` görünüyor. Bunlar öğretmenin kendi çıktıları; gerçek kayıtlar
(`wav.scp`) kullanılmamış. FastSpeech 2'nin config'inde ise hedef olarak `wav.scp` var.
ESPnet 0.8.0'ın `tts.sh` betiği, öğretmen teacher-forcing ile çalıştırılsaydı klasör adına
`_use_teacher_forcingtrue` eki koyardı. Klasör adında bu ek olmadığına göre öğretmenin
çıktıları büyük olasılıkla serbest üretimle alındı. Bu, FastSpeech makalesindeki dizi
düzeyinde damıtmayla (sequence-level KD) aynı yöntem. Bu sonuç klasör adından yapılmış bir
çıkarım; eğitim logu elimizde yok.

## Çalıştırma

`run_demo.bat` dosyasına çift tıklayın ya da bu klasörde şunu çalıştırın:

```powershell
& "$env:USERPROFILE\.venvs\kd-tts-demo\Scripts\python.exe" app.py
```

Uygulama önce modelleri yükleyip ısıtır (yaklaşık 30–40 s), sonra tarayıcıda
http://127.0.0.1:7870 adresini açar. `run_demo.bat` internete hiç çıkmaz
(`HF_HUB_OFFLINE=1`), çünkü modeller zaten önbellekte.

## Sekmeler

1. **Öğretmen ve öğrenci:** aynı cümleyi üç model seslendirir. Ekranda şunlar görünür:
   - ses ve mel-spektrogram,
   - model ve vocoder süreleri, RTF,
   - öğretmenin dikkat haritası,
   - otomatik dinleyicinin ne duyduğu (WER).

   "Zor" düğmeleri öğretmenin takıldığı cümleleri getirir. *Ayarlar* bölümündeki tohum
   değiştirilirse öğretmenin her seferinde farklı konuştuğu görülür.
2. **Damıtma nasıl oldu?** Öğretmenin her ses birimine harcadığı kare sayısı (dikkatten
   sayılan) ile öğrencinin kendi tahmini karşılaştırılır. Sonra öğrenci öğretmenin
   süreleriyle konuşturulur.
3. **Hız ayarı:** öğrenci, konuşma hızını tek bir çarpanla değiştirebilir.
4. **Sıcaklık (T):** Hinton'un BMW / çöp kamyonu / havuç örneği. Sayılar örnek amaçlı.
5. **Ölçüm sonuçları:** `results/benchmark.md` içeriği.

## Ölçüm

```powershell
& "$env:USERPROFILE\.venvs\kd-tts-demo\Scripts\python.exe" scripts\benchmark.py
```

Bu komut şunları yapar:
- 9 sabit cümle kullanır: 6 normal, 3 zor.
- Önce modelleri ısıtır.
- Öğretmeni 5 farklı tohumla, öğrencileri 3 tekrarla çalıştırır; her çalıştırmayı Distil-Whisper ile puanlar.

Çıktılar:
- `results/benchmark.csv`: her çalıştırma için bir satır.
- `results/benchmark.md`: özet.
- `results/audio/*.wav`: canlı demo çalışmazsa çalınacak yedek sesler. Depoya eklenmedi; aynı seslerin MP3 hâli `docs/audio/` içinde.
- `results/old/`: ilk tam koşu. O koşudaki eski metin normalleştirici 11 ve üstü sayıları yazıya çevirmiyordu. Sesler ikinci koşuyla birebir aynı: 63/63 transkript, 99/99 kare sayısı. Yalnızca süreler farklı.

Ek komutlar:
- `scripts\benchmark.py --summary-only`: yeniden ölçmeden CSV'den özeti yeniden üretir. WER'i güncel normalleştiriciyle tekrar puanlar.
- `scripts\durations.py`: öğrencinin süre tahminini öğretmeninkiyle karşılaştırır ve sonucu `results/durations.md` dosyasına yazar. Yaklaşık 2 dakika sürer.
- `scripts\other_pairs.py`: Whisper small.en → Distil-Whisper small.en ve BERT base → DistilBERT
  çiftlerini aynı bilgisayarda, 73 LibriSpeech kaydıyla (Panayotov vd., 2015, CC BY 4.0) ölçer
  (`results/other_pairs.md`); sayfadaki üç kayıt da buradan. Yaklaşık
  9 dakika sürer ve modelleri Hugging Face'ten indirir (yaklaşık 1,8 GB).
- `scripts\export_site.py`: web sürümünü (`docs/`) yeniden üretir. Önce benchmark çalışmış olmalı. Öğretmeni aynı tohumlarla yeniden çalıştırır ve kare sayılarının benchmark'takiyle birebir aynı çıktığını kontrol eder. Yaklaşık 5 dakika sürer.

## Sınırlamalar

- Yalnızca İngilizce, tek kadın konuşmacı (LJSpeech). Türkçe metni İngilizce gibi okurlar.
- Tek bir makinede ölçüldü (Intel i7-7700HQ, 4 iş parçacığı). Ses kalitesi için insan
  dinleme testi yapılmadı; WER'in bir kısmı dinleyici modelin kendi hatası.
- Öğrenci, öğretmenden daha fazla parametreye sahip. Hız kazancı küçülmekten değil,
  paralel üretimden geliyor.

## Kaynaklar

- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* NIPS DL Workshop 2015.
- Kim, Rush. *Sequence-Level Knowledge Distillation.* EMNLP 2016.
- Shen et al. *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions* (Tacotron 2). ICASSP 2018.
- Ren et al. *FastSpeech: Fast, Robust and Controllable Text to Speech.* NeurIPS 2019.
- Ren et al. *FastSpeech 2: Fast and High-Quality End-to-End Text to Speech.* ICLR 2021.
- Kong et al. *HiFi-GAN.* NeurIPS 2020.
- Hayashi et al. *ESPnet-TTS.* ICASSP 2020.
- Gandhi, von Platen, Rush. *Distil-Whisper.* arXiv:2311.00430, 2023.

## Kurulum notu

Python 3.12, `%USERPROFILE%\.venvs\kd-tts-demo` içinde. Windows'taki yol uzunluğu sınırı
yüzünden venv proje klasörünün dışında duruyor. Sürümler `requirements.txt` içinde.
`pyworld` paketinin Python 3.12 için Windows sürümü yok. Bu paket yalnızca eğitimde
kullanıldığı için `kd_tts/engine.py` onun yerine boş bir modül koyuyor.
