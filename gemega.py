import os
import base64
import wave
import streamlit as st
import numpy as np
import docx
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
TTS_MODEL = "gemini-2.5-flash-preview-tts"

MAX_CHUNK_CHARS = 900
TOP_K = 5

VOICE_OPTIONS = {"Kvinna": "Kore", "Man": "Puck"}

load_dotenv()
gclient = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def global_css():
    st.markdown(
        """
        <style>
          h1 { text-align: center; }

          .user-msg { width: fit-content; margin-left: auto; padding: 10px 10px; }
          .bot-msg  { width: fit-content; margin-right: auto; padding: 10px 10px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Filer förbehandling

def read_anything(uploaded) -> str:
    t = uploaded.type

    if t == "application/pdf":
        reader = PdfReader(uploaded)
        return "\n".join((p.extract_text() or "") for p in reader.pages)

    if t == "text/plain":
        return uploaded.read().decode("utf-8", errors="ignore")

    if t == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        d = docx.Document(uploaded)
        return "\n".join(p.text for p in d.paragraphs)

    raise ValueError("Filformatet stöds inte (endast txt/pdf/docx).")


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    text = text.strip()
    if not text:
        return []

    paras = [p.strip() for p in text.splitlines() if p.strip()]
    if not paras:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks, buff = [], ""
    for p in paras:
        add = f"{buff}\n\n{p}".strip() if buff else p
        if len(add) <= max_chars:
            buff = add
            continue

        if buff:
            chunks.append(buff)
        buff = p

    if buff:
        chunks.append(buff)

    return chunks

def embed_text(s: str) -> np.ndarray:
    res = gclient.models.embed_content(model=EMBED_MODEL, contents=s)
    emb = getattr(res, "embeddings", None)
    vec = emb[0].values if emb else res.embedding.values
    return np.array(vec, dtype=np.float32)


def embed_chunks(chunks: list[str]) -> np.ndarray:
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([embed_text(ch) for ch in chunks], axis=0)


def topk_chunks(question: str, chunks: list[str], vectors: np.ndarray, k: int = TOP_K) -> list[str]:
    if not chunks or vectors.size == 0:
        return []

    q = embed_text(question)
    denom = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q)
    sims = np.where(denom > 0, (vectors @ q) / denom, 0.0)

    idx = np.argsort(-sims)[:k]
    return [chunks[i] for i in idx]


# Gemini modell med text to speech, speech to text och chatt.

def transcribe_audio_bytes(audio_bytes: bytes, mime: str = "audio/wav") -> str:
    prompt = "Transkribera ljudet till text på svenska. Returnera bara transkriberingen utan extra förklaring."
    resp = gclient.models.generate_content(
        model=CHAT_MODEL,
        contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime)],
        config=types.GenerateContentConfig(temperature=0),
    )
    return (resp.text or "").strip()


def ask_doc_assistant(question: str, context_chunks: list[str]) -> str:
    instruction = (
        "Du är en hjälpsam assistent. "
        "Svara endast med stöd av KONTEXT. "
        "Om svaret inte finns i KONTEXT, säg att den informationen inte tillges i dokumentet."
    )
    context = "\n\n---\n\n".join(context_chunks)

    resp = gclient.models.generate_content(
        model=CHAT_MODEL,
        contents=f"{instruction}\n\nKONTEXT:\n{context}\n\nFRÅGA:\n{question}",
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=125000),
    )
    return (resp.text or "").strip()


def write_wav(path: str, pcm: bytes, rate: int = 24000, channels: int = 1, sample_width: int = 2):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def tts_to_wav(text: str, voice: str, out_path: str = "output.wav") -> str:
    resp = gclient.models.generate_content(
        model=TTS_MODEL,
        contents=f"Prata med en glad och motiverad ton: {text}",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    pcm = resp.candidates[0].content.parts[0].inline_data.data
    write_wav(out_path, pcm)
    return out_path


# Visuell styling för att testa

def autoplay_audio(wav_path: str):
    b64 = base64.b64encode(open(wav_path, "rb").read()).decode("utf-8")

    st.components.v1.html(
        f"""
        <style>
          .g-wrap {{
            width: 170px; height: 170px;
            margin: 18px auto 8px auto;
            display: grid; place-items: center;
            position: relative;
          }}
          .g-glow {{
            position: absolute; inset: -22px;
            border-radius: 999px;
            filter: blur(18px);
            opacity: 0.2;
            background: radial-gradient(circle, rgba(11,61,145,0.55), rgba(11,61,145,0.0));
            transition: opacity 0.08s linear;
            pointer-events: none;
          }}
          .g-letter {{
            font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
            font-weight: 900;
            font-size: 140px;
            line-height: 1;
            letter-spacing: -6px;

            background: linear-gradient(135deg,
              color-mix(in srgb, white calc(var(--mix) * 100%), #0b3d91),
              color-mix(in srgb, #0b3d91 calc(var(--mix) * 100%), white)
            );
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;

            text-shadow:
              0 18px 35px rgba(0,0,0,0.22),
              0 0 18px rgba(11,61,145,0.55);

            user-select: none;
          }}
        </style>

        <div class="g-wrap">
          <div class="g-glow" id="glow"></div>
          <div class="g-letter" id="g" style="--mix: 0;">G</div>
        </div>

        <audio id="audio" autoplay>
          <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>

        <script>
          const audio = document.getElementById("audio");
          const g = document.getElementById("g");
          const glow = document.getElementById("glow");

          const AudioContext = window.AudioContext || window.webkitAudioContext;
          const ctx = new AudioContext();
          const source = ctx.createMediaElementSource(audio);
          const analyser = ctx.createAnalyser();

          analyser.fftSize = 256;
          source.connect(analyser);
          analyser.connect(ctx.destination);

          const dataArray = new Uint8Array(analyser.frequencyBinCount);

          function animate() {{
            analyser.getByteFrequencyData(dataArray);

            let sum = 0;
            for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
            const volume = sum / dataArray.length;

            const mix = Math.min(1, Math.max(0, volume / 255));
            g.style.setProperty("--mix", mix.toFixed(3));
            glow.style.opacity = (0.10 + mix * 0.90).toFixed(3);

            requestAnimationFrame(animate);
          }}

          audio.onplay = () => {{
            if (ctx.state === "suspended") ctx.resume();
            animate();
          }};
        </script>
        """,
        height=220,
    )


# Appflöde

st.set_page_config(page_title="Gemega")
global_css()

state = st.session_state
defaults = {
    "chat_history": [],
    "last_audio_sig": None,
    "current_audio_path": None,
    "doc_name": None,
    "doc_chunks": [],
    "doc_vecs": np.empty((0, 0), dtype=np.float32),
}
for k, v in defaults.items():
    state.setdefault(k, v)


def process_question(q: str, voice: str):
    ctx = topk_chunks(q, state.doc_chunks, state.doc_vecs, k=TOP_K)
    a = ask_doc_assistant(q, ctx)
    wav_path = tts_to_wav(a, voice=voice, out_path="output.wav")

    state.current_audio_path = wav_path
    state.chat_history.append({"user": q, "bot": a})
    st.rerun()


with st.sidebar:
    st.title("Inställningar")
    voice = VOICE_OPTIONS[st.selectbox("Röst", list(VOICE_OPTIONS))]
    st.divider()

    uploaded = st.file_uploader("Välj filformat", type=["txt", "pdf", "docx"])
    if uploaded:
        with st.spinner("Bearbetar dokument..."):
            try:
                raw = read_anything(uploaded)
                state.doc_chunks = chunk_text(raw)
                state.doc_vecs = embed_chunks(state.doc_chunks)
                state.doc_name = uploaded.name
                st.success("Gemega klar")
            except Exception as e:
                st.error(f"Något gick fel: {e}")

    st.caption(f"Aktivt dokument: {state.doc_name}" if state.doc_name else "Inget dokument uppladdat ännu.")


st.title("Gemega")

audio = st.audio_input("Prata med mig")
if audio:
    audio_bytes = audio.getvalue()
    sig = (len(audio_bytes), hash(audio_bytes[:2048]))

    if sig != state.last_audio_sig:
        state.last_audio_sig = sig

        if not state.doc_chunks:
            st.warning("Du måste ladda upp ett dokument.")
        else:
            with st.spinner("Lyssnar och tänker..."):
                q = transcribe_audio_bytes(audio_bytes)
                process_question(q, voice)


typed = st.chat_input("Fråga vad som helst")
if typed:
    if not state.doc_chunks:
        st.error("Du måste ladda upp ett dokument.")
    else:
        with st.spinner("Tänker..."):
            process_question(typed, voice)


for row in state.chat_history:
    st.markdown(f'<div class="user-msg"><b>Du:</b> {row["user"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="bot-msg"><b>Gemega:</b> {row["bot"]}</div>', unsafe_allow_html=True)

if state.chat_history and state.current_audio_path:
    autoplay_audio(state.current_audio_path)
