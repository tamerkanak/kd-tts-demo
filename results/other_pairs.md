## Diğer öğretmen → öğrenci çiftleri

*2026-12-11 · Intel64 Family 6 Model 158 Stepping 9, GenuineIntel · torch 2.11.0+cpu, 4 iş parçacığı, yalnız CPU, fp32, tek tek (batch 1)*

### Konuşma tanıma: Whisper small.en → Distil-Whisper small.en (73 LibriSpeech kaydı, 481 s ses)

| Model | Rol | Parametre | Kodlayıcı / çözücü katmanı | Kayıt başına medyan süre | Toplam WER [%95 GA] |
|---|---|---|---|---|---|
| `openai/whisper-small.en` | Öğretmen | 241,7 M | 12 / 12 | 3,19 s | %5,0 [%3,4–%7,0] |
| `distil-whisper/distil-small.en` | Öğrenci | 166,1 M | 12 / 4 | 2,78 s | %6,1 [%4,2–%8,2] |

Öğrenci kayıt başına medyan **1,2×** hızlı. WER: iki tarafta da Whisper'ın İngilizce metin normalleştiricisi (transformers `EnglishTextNormalizer`: küçük harf, noktalama silinir, "Mr." = "mister", sayılar rakamla); Distil-Whisper makalesi ve Open ASR Leaderboard da bunu kullanıyor. Greedy çözme; süre yalnızca `generate`. Güven aralığı: kayıtlar üzerinden bootstrap (2000 tekrar).

Sürenin kodlayıcıda geçen payı (öğrencide öğretmenden aynen kopyalandı): öğretmen %62,5, öğrenci %74,7 (4–10 s'lik ilk 5 kayıt, medyan). Hız kazancı yalnızca çözücüden geliyor.

### Metin: BERT base → DistilBERT base (73 cümle, her birinde bir kelime gizli)

| Model | Rol | Parametre | Katman | Cümle başına medyan süre | Gizli kelimeyi ilk tahminde bulma |
|---|---|---|---|---|---|
| `google-bert/bert-base-uncased` | Öğretmen | 109,5 M | 12 | 38,8 ms | %11,0 |
| `distilbert/distilbert-base-uncased` | Öğrenci | 67,0 M | 6 | 23,1 ms | %12,3 |

Öğrenci cümle başına medyan **1,7×** hızlı ve ilk tahmini öğretmeninkiyle **%46,6** oranında aynı. Gizlenen kelime: her LibriSpeech cümlesinde sözlükte tek parça olan, en az 4 harfli en uzun kelime.
