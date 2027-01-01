import os
import json
import soundfile as sf
from kokoro import KPipeline
import whisper

os.makedirs("output", exist_ok=True)

with open("copione.txt", "r", encoding="utf-8") as f:
    testo = f.read().strip()

print("1/2 Generazione voce con Kokoro...")
# 'i' = italiano. Se la voce di default non è supportata, cambia con 'if_sara' o 'im_nicola'
pipeline = KPipeline(lang_code='i')
generator = pipeline(testo, voice='if_sara', speed=1.08)

audio_chunks = []
for _, _, audio in generator:
    audio_chunks.append(audio)

import numpy as np
full_audio = np.concatenate(audio_chunks)
sf.write("output/voce.wav", full_audio, 24000)

print("2/2 Estrazione timestamp parola per parola con Whisper...")
model = whisper.load_model("small")
result = model.transcribe("output/voce.wav", language="it", word_timestamps=True)

words = []
for seg in result.get("segments", []):
    for w in seg.get("words", []):
        words.append({
            "word": w["word"].strip(),
            "start": round(w["start"], 3),
            "end": round(w["end"], 3)
        })

with open("output/voce.json", "w", encoding="utf-8") as f:
    json.dump({"duration": round(len(full_audio) / 24000, 3), "words": words}, f, ensure_ascii=False, indent=2)

print("Fatto! Salvati output/voce.wav e output/voce.json")
