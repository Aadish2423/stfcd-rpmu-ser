# EmoAssist: emotion-aware conversational AI assistant

EmoAssist is a voice assistant that listens to **how** you say something, not only **what** you say.
Each spoken turn goes through two steps at the same time:

- **Speech-to-text:** Whisper (`openai/whisper-small`) transcribes the words.
- **Speech emotion recognition:** the STFCD-RPMU-SER model from this repository predicts the
  emotion, its confidence and the probability of all eight emotions.

The transcript, the detected emotion and the conversation history go to a large language model
through **emotion-aware contextual prompting**. The model's reply is then spoken by a
text-to-speech voice whose **speaking rate and pitch follow the emotion**.

```
            ┌─ Whisper STT ───────────── transcript ─┐
audio ──────┤                                        ├─► emotion-aware prompt ─► LLM ─► reply ─► TTS (rate, pitch)
            └─ STFCD-RPMU-SER ── emotion, confidence ┘        + history
```

## Two modes, side by side

| Mode | LLM sees | Voice |
|---|---|---|
| **Standard AI** | the transcript only | neutral (rate ±0%, pitch ±0%) |
| **Emotion-Aware AI** | the transcript + `[Voice emotion: sad (82% confidence) \| response style: compassionate …]` | rate and pitch follow the emotion |

Choose **Compare both** to send the same clip through both modes. Each mode keeps its own
conversation thread, and you can play both spoken replies one after the other.

### Emotion → response style

| Detected emotion | Response style | Rate | Pitch |
|---|---|---|---|
| neutral | natural | ±0% | ±0% |
| calm | relaxed | −5% | ±0% |
| happy | enthusiastic | +12% | +15% |
| surprised | engaged | +8% | +12% |
| sad | compassionate | −15% | −10% |
| angry | patient | −12% | −6% |
| fearful | reassuring | −10% | −5% |
| disgust | understanding | −5% | −4% |

If the SER confidence is below **45%** (`EMOASSIST_LOW_CONFIDENCE`), the prediction counts as
uncertain. The Emotion-Aware reply then uses a neutral style and a neutral voice.

## Run

From the repository root:

```bash
pip install -r requirements.txt -r webapp/requirements.txt -r emoassist/requirements.txt
python emoassist/server.py          # http://127.0.0.1:8100
```

On Windows, you can double-click `emoassist/start.bat` instead. The first start downloads Whisper
small and WavLM Base+ from Hugging Face.

### Inputs

- **Record** from the microphone, up to 15 s.
- **Upload** an audio file of 1–20 s (WAV, MP3, M4A, OGG).
- **Samples**: one RAVDESS sentence ("Kids are talking by the door") acted with eight emotions.
  The words never change, so differences between the two modes come only from the tone of voice.

### LLM back ends

Pick the back end in the page header.

| Provider | Setup | Notes |
|---|---|---|
| **Ollama** (default) | Install [Ollama](https://ollama.com) and run `ollama pull qwen3:4b-instruct-2507-q4_K_M` | Local, free, private |
| **Claude Opus 5.5** | `ant auth login`, or set `ANTHROPIC_API_KEY` | Anthropic API, billed per token; uses low effort and server-side refusal fallbacks |

### TTS

- **Windows:** EmoAssist uses the built-in SAPI voices through SSML `<prosody rate pitch>`. It
  works offline with nothing to install. Change the voice with `EMOASSIST_VOICE`.
- **Other systems:** the browser speaks the reply with the Web Speech API, at the same rate and pitch.

### Settings (environment variables)

| Variable | Default |
|---|---|
| `EMOASSIST_WHISPER` | `openai/whisper-small` |
| `EMOASSIST_OLLAMA_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `EMOASSIST_CLAUDE_MODEL` | `claude-opus-5-5` |
| `EMOASSIST_VOICE` | `Microsoft Zira Desktop` |
| `EMOASSIST_LOW_CONFIDENCE` | `0.45` |

## API

`POST /api/turn` takes multipart fields:
- `audio`
- `mode`: `standard`, `emotion` or `compare`
- `session_id`
- `provider`: `ollama` or `claude`

It returns:
- the transcript
- the emotion: label, confidence, probabilities, and a `low_confidence` flag
- for each mode run: the reply text, a URL for the spoken reply, the delivery (style, rate,
  pitch), the exact prompt sent to the LLM, and timings

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/reset` | Clears a session's conversation history |
| `GET` | `/api/config` | Lists the providers, the samples and the style table |

## Layout

```
emoassist/
├── server.py            # FastAPI app: parallel STT + SER, per-mode LLM + TTS
├── assistant/
│   ├── stt.py           # Whisper transcription
│   ├── emotion.py       # SER wrapper + emotion → style/prosody policy
│   ├── llm.py           # prompts, conversation threads, Ollama and Claude back ends
│   ├── tts.py           # SSML prosody TTS (Windows SAPI)
│   └── tts_sapi.ps1
├── static/              # UI (index.html, styles.css, app.js)
└── samples/             # 8 RAVDESS demo clips (CC BY-NC-SA 4.0)
```

## Limitations

- The SER model was trained on acted English speech (RAVDESS). On everyday recordings its
  predictions are only indicative, and low-confidence results fall back to neutral.
- The sample clips come from the SER training set, so the model is very confident on them.
- The local 4B LLM sometimes gives off-topic replies to the fixed RAVDESS sentence. Claude
  follows the style instructions more reliably.
