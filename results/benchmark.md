## Ölçüm sonuçları

*2026-12-07 · Intel64 Family 6 Model 158 Stepping 9, GenuineIntel · torch 2.11.0+cpu, 4 iş parçacığı, yalnız CPU · toplam ölçüm süresi 13,5 dk*

Protokol: önce ısınma; öğretmen 5 farklı tohumla, öğrenciler 3 tekrar (her tekrarda birebir aynı ses); modeller her cümlede sırayla çalıştırıldı. Vocoder üç model için aynı: `espnet/fastspeech2_conformer_hifigan`.

### Hız (normal cümleler, medyan)

| Model | Rol | Parametre | Akustik model (s) | Vocoder (s) | Toplam (s) | RTF yalnız model | RTF toplam |
|---|---|---|---|---|---|---|---|
| Tacotron 2 | Öğretmen | 26,7 M | 2,889 | 3,54 | 6,44 | 0,459 | 1,01 |
| FastSpeech | Öğrenci | 51,7 M | 0,261 | 3,56 | 3,80 | 0,045 | 0,64 |
| FastSpeech 2 | Karşılaştırma | 37,1 M | 0,440 | 3,59 | 4,12 | 0,072 | 0,67 |

**Öğretmen / öğrenci süre oranı** (cümle başına medyan oran; köşeli parantezde en düşük–en yüksek cümle):

- FastSpeech: akustik aşamada **10,8×** [7,3–12,7], vocoder dahil uçtan uca **1,7×** [1,6–1,9]
- FastSpeech 2: akustik aşamada **6,6×** [5,5–7,7], vocoder dahil uçtan uca **1,7×** [1,6–1,9]

### Anlaşılırlık (otomatik dinleyiciyle kelime hata oranı, WER)

Kelime ağırlıklı toplam WER: bütün cümlelerdeki hatalı kelimeler / toplam kelime. Öğretmenin her cümlesi 5 tohumun ortalaması. Köşeli parantez: cümleler üzerinden bootstrap %95 güven aralığı (2000 tekrar). Az cümle olduğu için aralıklar geniş.

| Cümle grubu | Kelime | Tacotron 2 (öğretmen) | FastSpeech (öğrenci) | FastSpeech 2 | Öğretmen − öğrenci farkı |
|---|---|---|---|---|---|
| Normal (6 cümle) | 101 | %21,4 [%8–%41] | %8,9 [%2–%21] | %13,9 [%4–%30] | 12,5 puan [5; 23] |
| Zor (3 cümle) | 40 | %85,0 [%19–%238] | %40,0 [%8–%100] | %157,5 [%20–%475] | 45,0 puan [-1; 138] |

### Cümle cümle: öğretmen takılıyor mu?

Öğretmen için 5 tohumun sonucu. "Bozuk" = WER > %50. "Atlanan fonem" = öğretmenin dikkatinin hiç uğramadığı ses birimi sayısı (öğrencide süre tahmini 0 olan). Odak oranı = dikkatin ne kadar net tek bir sese baktığı (yüksek = net). Öğrenciler her seferinde aynı sesi ürettiği için tek değer.

| Cümle | Tür | Öğretmen WER medyan (aralık) | Öğretmen bozuk | Öğretmen atlanan fonem | Öğretmen odak oranı | FastSpeech WER | FastSpeech atlanan fonem | FastSpeech 2 WER |
|---|---|---|---|---|---|---|---|---|
| Good morning. | normal | %100 (%0–%200) | 4/5 | 0 (0–0) | 0,63 | %50 | 0 | %100 |
| Hello everyone, today I will show you… | normal | %18 (%6–%35) | 0/5 | 0 (0–2) | 0,61 | %12 | 0 | %0 |
| Knowledge distillation transfers what… | normal | %58 (%50–%58) | 3/5 | 0 (0–0) | 0,62 | %33 | 0 | %33 |
| The weather in Istanbul is cold and r… | normal | %31 (%0–%38) | 0/5 | 0 (0–0) | 0,62 | %0 | 0 | %19 |
| Text to speech systems turn written w… | normal | %23 (%23–%32) | 0/5 | 2 (0–2) | 0,59 | %9 | 0 | %23 |
| The teacher model speaks one frame at… | normal | %0 (%0–%3) | 0/5 | 0 (0–0) | 0,62 | %0 | 0 | %0 |
| the the the the the the the the the t… | zor | %158 (%100–%633) | 5/5 | 1 (1–1) | 0,39 | %100 | 0 | %475 |
| One two three four five six seven eig… | zor | %20 (%7–%27) | 0/5 | 0 (0–0) | 0,60 | %20 | 0 | %20 |
| Supercalifragilisticexpialidocious is… | zor | %23 (%8–%23) | 0/5 | 0 (0–0) | 0,62 | %8 | 0 | %23 |

### Notlar

- Otomatik dinleyici: `distil-whisper/distil-small.en` (o da damıtılmış bir model). Metin normalleştirme: küçük harf, noktalama silinir, tire boşluk olur, 0–999 arası rakamlar İngilizce yazıyla; eş sesli kelimeler (two/to, four/for) birleştirilmez. Gerçek insan kaydında (12 LibriSpeech örneği) bu dinleyicinin kendi WER'i ~%6; yani WER'in bir kısmı dinleyicinin hatası.
- Çok kısa seste (Good morning.) ve tekrarlı cümlede (the the the…) dinleyici güvenilmez: kısa seste uydurabilir, tekrarları birleştirebilir. Orada atlanan fonem ve odak oranı daha iyi gösterge.
- Tek makine, yalnız İngilizce (LJSpeech, tek kadın konuşmacı), ses kalitesi için insan dinleme testi yok.
