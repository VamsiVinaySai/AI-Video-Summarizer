import os, re, json, time, glob, datetime, textwrap, subprocess, tempfile, traceback
import torch
import whisper
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Video Summarizer", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&family=DM+Mono:wght@400;500&display=swap');
:root{--amber:#f5a623;--amber-dim:#c4851c;--green:#3ecf8e;--red:#f56565;
      --bg:#0a0b0f;--card:#12141a;--input:#1a1d26;--border:#2a2d3a;
      --text:#e8eaf0;--muted:#6b7280;--glow:rgba(245,166,35,.15);}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg)!important;color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}
::-webkit-scrollbar{width:5px;} ::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
.hero{background:linear-gradient(135deg,#0f1117,#1a1225,#0f1117);border:1px solid var(--border);
      border-radius:16px;padding:2.5rem 3rem;margin-bottom:2rem;position:relative;overflow:hidden;}
.hero::before{content:'';position:absolute;top:-60px;left:-60px;width:280px;height:280px;
              background:radial-gradient(circle,rgba(245,166,35,.12),transparent 70%);pointer-events:none;}
.hero-title{font-family:'Syne',sans-serif;font-size:2.6rem;font-weight:800;letter-spacing:-.03em;
            background:linear-gradient(90deg,#f5a623,#f5d06a,#f5a623);-webkit-background-clip:text;
            -webkit-text-fill-color:transparent;margin:0 0 .4rem;}
.hero-sub{color:var(--muted);font-size:1rem;font-weight:300;margin:0;}
.badge{display:inline-block;background:rgba(62,207,142,.15);color:var(--green);
       border:1px solid rgba(62,207,142,.3);border-radius:20px;font-size:.75rem;
       padding:2px 10px;margin-left:10px;vertical-align:middle;}
.card-title{font-family:'Syne',sans-serif;font-size:.8rem;font-weight:700;letter-spacing:.12em;
            text-transform:uppercase;color:var(--amber);margin-bottom:.8rem;}
.stButton>button{background:linear-gradient(135deg,var(--amber),var(--amber-dim))!important;
                 color:#000!important;font-family:'Syne',sans-serif!important;font-weight:700!important;
                 border:none!important;border-radius:8px!important;padding:.65rem 1.8rem!important;
                 transition:all .2s!important;width:100%!important;}
.stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 4px 20px rgba(245,166,35,.35)!important;}
.stDownloadButton>button{background:transparent!important;border:1px solid var(--border)!important;
                          color:var(--text)!important;border-radius:8px!important;width:100%!important;}
.stDownloadButton>button:hover{border-color:var(--amber)!important;color:var(--amber)!important;}
.stTextInput>div>div>input,.stTextArea>div>div>textarea{background:var(--input)!important;
   border:1px solid var(--border)!important;color:var(--text)!important;border-radius:8px!important;}
.stSelectbox>div>div{background:var(--input)!important;border:1px solid var(--border)!important;border-radius:8px!important;}
[data-testid="stSidebar"]{background:var(--card)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{color:var(--text)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--card);border-radius:10px 10px 0 0;gap:0;}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--muted)!important;
    font-family:'Syne',sans-serif!important;font-size:.8rem!important;font-weight:600!important;
    padding:.6rem 1.5rem!important;border-bottom:2px solid transparent!important;}
.stTabs [aria-selected="true"]{color:var(--amber)!important;border-bottom-color:var(--amber)!important;}
[data-testid="stMetric"]{background:var(--input);border:1px solid var(--border);border-radius:10px;padding:1rem;}
[data-testid="stMetricValue"]{font-family:'Syne',sans-serif!important;font-size:1.6rem!important;color:var(--amber)!important;}
[data-testid="stMetricLabel"]{font-size:.75rem!important;text-transform:uppercase!important;color:var(--muted)!important;}
.stProgress>div>div>div{background:var(--amber)!important;}
.result-box{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:2rem;margin-top:.5rem;}
hr{border-color:var(--border)!important;margin:1.5rem 0;}
.mono{font-family:'DM Mono',monospace;font-size:.85rem;color:var(--muted);}
.warn-box{background:rgba(245,166,35,.08);border:1px solid var(--amber);border-radius:10px;padding:1rem 1.2rem;margin:.8rem 0;}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
OUTPUT_DIR   = tempfile.mkdtemp(prefix="summarizer_")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
GEMINI_MODEL = "gemini-2.5-flash-lite"

WHISPER_MODELS = {
    "tiny   — fastest, basic accuracy":    "tiny",
    "base   — fast, decent accuracy":      "base",
    "small  — balanced (recommended)":     "small",
    "medium — good accuracy":              "medium",
    "large-v3 — best accuracy (slow)":    "large-v3",
}
GEMINI_MODELS = {
    "Gemini 2.5 Flash Lite (FREE · fastest)": "gemini-2.5-flash-lite",
    "Gemini 2.5 Flash     (FREE · balanced)": "gemini-2.5-flash",
    "Gemini 2.5 Pro       (FREE · best)":     "gemini-2.5-pro",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt_ts(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def extract_video_id(url):
    for pat in [r"[?&]v=([A-Za-z0-9_-]{11})", r"youtu\.be/([A-Za-z0-9_-]{11})",
                r"shorts/([A-Za-z0-9_-]{11})", r"embed/([A-Za-z0-9_-]{11})"]:
        m = re.search(pat, url)
        if m: return m.group(1)
    return None

def segment_context(segs, max_chars=14000):
    lines = [f"[{fmt_ts(s['start'])}] {s['text'].strip()}" for s in segs]
    full  = "\n".join(lines)
    return full[:max_chars] + "\n...[truncated]" if len(full) > max_chars else full

# ── YouTube transcript (simple: API then Supadata) ────────────────────────────
def get_yt_transcript(video_id):
    """Try youtube-transcript-api, then Supadata. Returns (dict|None, error|None)."""
    # Method 1: youtube-transcript-api
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        try:
            raw = YouTubeTranscriptApi.get_transcript(video_id)
        except AttributeError:
            raw = YouTubeTranscriptApi().fetch(video_id)
        segs, parts = [], []
        for i, e in enumerate(raw):
            txt   = (e.get("text","") if isinstance(e,dict) else getattr(e,"text","")).strip()
            start = float(e.get("start",0) if isinstance(e,dict) else getattr(e,"start",0))
            dur   = float(e.get("duration",2) if isinstance(e,dict) else getattr(e,"duration",2))
            if txt: segs.append({"id":i,"start":start,"end":start+dur,"text":txt}); parts.append(txt)
        if segs:
            return {"text":" ".join(parts),"segments":segs,"language":"en","_source":"youtube-transcript-api"}, None
    except Exception as e1:
        pass

    # Method 2: Supadata (free, no key needed, uses own servers)
    try:
        import requests as _r
        resp = _r.get("https://api.supadata.ai/v1/youtube/transcript",
                      params={"url":f"https://www.youtube.com/watch?v={video_id}","text":"false"},
                      timeout=20)
        if resp.status_code == 200:
            data, segs, parts = resp.json(), [], []
            for i,item in enumerate(data.get("content",[])):
                txt = str(item.get("text","")).strip()
                if not txt: continue
                start = float(item.get("offset",0))/1000
                dur   = float(item.get("duration",2000))/1000
                segs.append({"id":i,"start":start,"end":start+dur,"text":txt}); parts.append(txt)
            if segs:
                return {"text":" ".join(parts),"segments":segs,
                        "language":data.get("lang","en"),"_source":"supadata"}, None
    except Exception as e2:
        pass

    return None, "Captions not available via API from this IP (YouTube blocks cloud servers)."

# ── Audio extraction ───────────────────────────────────────────────────────────
def get_audio(source, output_dir, uploaded_bytes=None):
    """Extract audio → 16kHz mono WAV. Source = URL or local path."""
    os.makedirs(output_dir, exist_ok=True)
    wav = os.path.join(output_dir, "audio.wav")

    if uploaded_bytes is not None:
        raw = os.path.join(output_dir, "upload.mp4")
        with open(raw,"wb") as f: f.write(uploaded_bytes)
        video_path = raw
    elif source.startswith("http"):
        tmp = os.path.join(output_dir, "yt_audio.%(ext)s")
        cookies_file = st.session_state.get("_cookies_file")
        cmd = ["yt-dlp","--format","bestaudio/best","--output",tmp,
               "--no-playlist","--quiet","--no-check-certificate",
               "--force-ipv4","--sleep-requests","1",
               "--extractor-args","youtube:player_client=ios,android", source]
        if cookies_file and os.path.exists(cookies_file):
            cmd = cmd[:-1] + ["--cookies", cookies_file, cmd[-1]]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"yt-dlp failed:\n{r.stderr[:400]}")
        found = next((os.path.join(output_dir,f"yt_audio.{e}")
                      for e in ["webm","m4a","mp4","opus","ogg","mp3"]
                      if os.path.exists(os.path.join(output_dir,f"yt_audio.{e}"))), None)
        if not found: raise FileNotFoundError("Audio file not found after yt-dlp download.")
        video_path = found
    else:
        if not os.path.exists(source): raise FileNotFoundError(source)
        video_path = source

    r = subprocess.run(["ffmpeg","-i",video_path,"-vn","-acodec","pcm_s16le",
                         "-ar","16000","-ac","1","-y",wav], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(f"FFmpeg failed:\n{r.stderr[:300]}")
    return wav

# ── Whisper transcription ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_whisper(model_name, device): return whisper.load_model(model_name, device=device)

def transcribe(audio_path, model_name, device):
    model  = load_whisper(model_name, device)
    result = model.transcribe(audio_path, verbose=False, fp16=(device=="cuda"),
                               condition_on_previous_text=True)
    return result

# ── Gemini insights ────────────────────────────────────────────────────────────
def generate_insights(transcription, api_key, gemini_model=GEMINI_MODEL):
    from google import genai
    from google.genai import types

    text, segs, lang = transcription["text"], transcription["segments"], transcription.get("language","en")
    ctx = segment_context(segs)

    system = "You are an expert video analyst. Respond in clean Markdown. Be concise and educational."
    prompt = textwrap.dedent(f"""
    Analyze this video transcript (language: {lang.upper()}, ~{len(text.split()):,} words):
    ---
    {ctx}
    ---
    Generate ALL sections below in Markdown:

    ## 📋 EXECUTIVE SUMMARY
    150-200 word professional summary: main topic, key arguments, target audience, tone.

    ## 🔑 KEY MOMENTS
    6-10 significant moments with timestamps:
    - `[MM:SS]` **Title** — description

    ## 📌 MAIN TOPICS COVERED
    5-8 topics as bullet points with 1-sentence explanations.

    ## 💡 KEY TAKEAWAYS
    5 actionable insights from the video.

    ## ❓ COMPREHENSION QUIZ
    5 multiple-choice questions:
    **Q1. [Question]**
    - A) ... B) ... C) ... D) ...

    ## 📝 ANSWER KEY
    Q1: X | Q2: X | Q3: X | Q4: X | Q5: X  (with 1-sentence explanations)

    ## 📊 CONTENT METADATA
    - **Duration**: Short/Medium/Long  - **Type**: Tutorial/Lecture/Interview/Other
    - **Level**: Beginner/Intermediate/Advanced  - **Subject**: [domain]
    """)

    client = genai.Client(api_key=api_key)
    for model in [gemini_model, "gemini-2.5-flash-lite", "gemini-2.5-flash"]:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system, max_output_tokens=3000, temperature=0.4))
                return resp.text
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if attempt < 2: time.sleep(15 * (attempt+1)); continue
                    break
                raise
    raise RuntimeError("Gemini quota exhausted on all models.")

# ── Export ─────────────────────────────────────────────────────────────────────
def export_results(insights, transcription, source_name, output_dir):
    ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe  = re.sub(r"[^\w\-]","_",source_name)[:40]
    text  = transcription["text"]; segs = transcription["segments"]
    lang  = transcription.get("language","?"); dur = segs[-1]["end"] if segs else 0

    header = (f"# 🎬 AI Video Summarizer — Report\n"
              f"**Source:** {source_name}  |  **Generated:** {datetime.datetime.now():%Y-%m-%d %H:%M}  "
              f"|  **Language:** {lang.upper()}  |  **Duration:** {fmt_ts(dur)}  "
              f"|  **Words:** {len(text.split()):,}\n\n---\n\n")

    transcript_section = "\n\n---\n## 📄 FULL TRANSCRIPT\n\n" + \
                         "".join(f"**[{fmt_ts(s['start'])}]** {s['text'].strip()}\n\n" for s in segs)
    report = header + insights + transcript_section

    paths = {}
    for ext, content in [("md", report),
                          ("txt", re.sub(r"[#*`_~|]","",re.sub(r"\n{3,}","\n\n",report)))]:
        p = os.path.join(output_dir, f"{safe}_{ts}.{ext}")
        with open(p,"w",encoding="utf-8") as f: f.write(content)
        paths[ext] = p

    p = os.path.join(output_dir, f"{safe}_{ts}.json")
    with open(p,"w",encoding="utf-8") as f:
        json.dump({"source":source_name,"language":lang,"text":text,
                   "segments":[{"start":s["start"],"end":s["end"],"text":s["text"]} for s in segs]},
                  f, indent=2, ensure_ascii=False)
    paths["json"] = p
    return paths

# ── Session state ──────────────────────────────────────────────────────────────
for k in ("results","transcription","file_paths","error"):
    if k not in st.session_state: st.session_state[k] = None

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 .5rem">
      <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:800;color:#f5a623;">
        ⚙️ Configuration
      </div>
    </div>""", unsafe_allow_html=True)

    # API Key
    st.markdown('<div class="card-title">🔑 Gemini API Key</div>', unsafe_allow_html=True)
    _env_key = os.environ.get("GEMINI_API_KEY","").strip()
    if _env_key:
        st.success(f"✅ Loaded from HF Secrets (...{_env_key[-6:]})")
        _sidebar_key = st.text_input("Override key (optional)", type="password",
                                      placeholder="Leave blank to use secret above",
                                      label_visibility="collapsed", key="sb_key")
    else:
        st.warning("⚠️ No key in HF Secrets")
        _sidebar_key = st.text_input("Gemini API Key", type="password",
                                      placeholder="AIza...", label_visibility="collapsed",
                                      key="sb_key",
                                      help="Get free key at https://aistudio.google.com/app/apikey")

    # Resolve key
    try:   _secret_key = st.secrets.get("GEMINI_API_KEY","").strip()
    except: _secret_key = ""
    resolved_key = _env_key or _secret_key or _sidebar_key.strip() or None

    st.markdown("---")

    # Whisper model
    st.markdown('<div class="card-title">🎙️ Whisper Model</div>', unsafe_allow_html=True)
    w_label = st.selectbox("whisper", list(WHISPER_MODELS.keys()), index=2,
                            label_visibility="collapsed", key="w_model")
    selected_whisper = WHISPER_MODELS[w_label]

    # Gemini model
    st.markdown('<div class="card-title" style="margin-top:.8rem">🤖 Gemini Model</div>', unsafe_allow_html=True)
    g_label = st.selectbox("gemini", list(GEMINI_MODELS.keys()), index=0,
                            label_visibility="collapsed", key="g_model")
    selected_gemini = GEMINI_MODELS[g_label]

    st.markdown("---")

    # Runtime
    st.markdown('<div class="card-title">🖥️ Runtime</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="mono">Device : {"🟢 GPU (CUDA)" if DEVICE=="cuda" else "🟡 CPU"}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="mono">PyTorch: {torch.__version__}</div>', unsafe_allow_html=True)
    if DEVICE == "cuda":
        st.markdown(f'<div class="mono">GPU    : {torch.cuda.get_device_name(0)}</div>', unsafe_allow_html=True)
    else:
        st.caption("💡 YouTube audio download + Whisper works on CPU but is slower. Upload small files for faster results.")

    st.markdown("---")

    # YouTube Cookies
    st.markdown('<div class="card-title">🍪 YouTube Cookies (optional)</div>', unsafe_allow_html=True)
    st.caption("Paste cookies.txt to bypass bot detection when using YouTube URLs.")
    _cookies_txt = st.text_area("cookies", placeholder="# Netscape HTTP Cookie File\n.youtube.com ...",
                                 height=100, label_visibility="collapsed", key="cookies_txt")
    _cookies_file = None
    if _cookies_txt.strip():
        _cookies_file = os.path.join(OUTPUT_DIR, "cookies.txt")
        with open(_cookies_file,"w") as f: f.write(_cookies_txt.strip())
        st.session_state["_cookies_file"] = _cookies_file
        st.success("✅ Cookies saved")
    else:
        st.session_state["_cookies_file"] = None

    st.markdown("---")
    st.caption("AI Video Summarizer · Whisper + Gemini")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-title">🎬 AI Video Summarizer <span class="badge">FREE</span></div>
  <p class="hero-sub">Transcribe any video with OpenAI Whisper · Generate summaries, key moments
  &amp; a quiz with Google Gemini.</p>
</div>""", unsafe_allow_html=True)

if not resolved_key:
    st.warning("**🔑 Gemini API Key required.** Add it in the sidebar or set `GEMINI_API_KEY` in HF Space Secrets.")

# ── Source selection ───────────────────────────────────────────────────────────
st.markdown('<div class="card-title">📥 Video Source</div>', unsafe_allow_html=True)

source_type = st.radio("source", ["📁  Upload Video File", "🌐  YouTube URL"],
                        horizontal=True, label_visibility="collapsed")

col_in, col_btn = st.columns([3,1], gap="medium")
with col_in:
    youtube_url   = ""
    uploaded_file = None
    source_name   = "video"

    if source_type == "📁  Upload Video File":
        uploaded_file = st.file_uploader("Upload video",
                                          type=["mp4","mkv","avi","mov","webm","m4v"],
                                          label_visibility="collapsed")
        if uploaded_file: source_name = uploaded_file.name
        st.caption("✅ Upload always works — recommended path on HF Spaces.")
    else:
        youtube_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...",
                                     label_visibility="collapsed")
        source_name = youtube_url or "youtube"
        st.markdown("""
        <div class="warn-box">
        ⚠️ <b>YouTube URLs may fail on HF Spaces free CPU</b> because YouTube blocks cloud server IPs.<br>
        If it fails: download the video locally → switch to <b>📁 Upload Video File</b>.<br>
        Or paste your <b>YouTube cookies</b> in the sidebar to bypass bot detection.
        </div>""", unsafe_allow_html=True)

with col_btn:
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    run = st.button("🚀  Analyse Video", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
if run:
    st.session_state.update(results=None, transcription=None, file_paths=None, error=None)

    errors = []
    if not resolved_key:             errors.append("Gemini API key is required.")
    if source_type == "📁  Upload Video File" and not uploaded_file: errors.append("Please upload a video file.")
    if source_type == "🌐  YouTube URL" and not youtube_url.strip(): errors.append("Please enter a YouTube URL.")
    if errors:
        for e in errors: st.error(f"❌ {e}")
    else:
        prog = st.progress(0, text="Starting…")
        t0   = time.time()
        transcription = None

        try:
            # ── PATH A: YouTube URL ────────────────────────────────────────────
            if source_type == "🌐  YouTube URL":
                video_id = extract_video_id(youtube_url.strip())
                if not video_id:
                    raise ValueError(f"Could not parse a YouTube video ID from: {youtube_url}")

                # Step 1a — Try caption APIs (fast, no download needed)
                with st.spinner("📋 Checking for captions…"):
                    prog.progress(10, "Fetching captions…")
                    transcription, cap_err = get_yt_transcript(video_id)

                if transcription:
                    w = len(transcription["text"].split())
                    st.success(f"✅ Captions fetched ({transcription['_source']}) — {w:,} words, no audio download needed!")
                    prog.progress(50, f"Captions loaded ({w:,} words)")
                else:
                    # Step 1b — Download audio + Whisper
                    st.info(f"ℹ️ Captions not available ({cap_err}). Downloading audio and transcribing with Whisper…")
                    with st.spinner("🎵 Downloading audio from YouTube…"):
                        prog.progress(15, "Downloading audio…")
                        audio_path = get_audio(youtube_url.strip(), OUTPUT_DIR)
                    st.success(f"✅ Audio downloaded ({os.path.getsize(audio_path)/1e6:.1f} MB)")

                    with st.spinner(f"🎙️ Transcribing with Whisper [{selected_whisper}]…"):
                        prog.progress(30, "Transcribing…")
                        t_start = time.time()
                        transcription = transcribe(audio_path, selected_whisper, DEVICE)
                        elapsed = time.time() - t_start
                    w = len(transcription["text"].split())
                    st.success(f"✅ Transcribed {w:,} words in {elapsed:.0f}s")
                    prog.progress(50, f"Transcription done ({w:,} words)")

            # ── PATH B: Uploaded file ──────────────────────────────────────────
            else:
                with st.spinner("🎵 Extracting audio…"):
                    prog.progress(10, "Extracting audio…")
                    audio_path = get_audio("", OUTPUT_DIR, uploaded_bytes=uploaded_file.read())
                mb = os.path.getsize(audio_path) / 1e6
                st.success(f"✅ Audio extracted ({mb:.1f} MB)")

                with st.spinner(f"🎙️ Transcribing with Whisper [{selected_whisper}]…"):
                    prog.progress(25, "Loading Whisper model…")
                    t_start = time.time()
                    transcription = transcribe(audio_path, selected_whisper, DEVICE)
                    elapsed = time.time() - t_start
                w = len(transcription["text"].split())
                lang = transcription.get("language","?").upper()
                st.success(f"✅ Transcribed {w:,} words · Language: {lang} · {elapsed:.0f}s")
                prog.progress(50, f"Transcription done ({w:,} words)")

            # ── Gemini analysis (both paths) ────────────────────────────────────
            with st.spinner(f"🤖 Generating AI insights [{selected_gemini}]…"):
                prog.progress(55, "Calling Gemini…")
                ai_start = time.time()
                insights = generate_insights(transcription, resolved_key, selected_gemini)
                ai_elapsed = time.time() - ai_start
            st.success(f"✅ AI analysis complete in {ai_elapsed:.0f}s")

            # ── Export ──────────────────────────────────────────────────────────
            with st.spinner("💾 Saving files…"):
                prog.progress(90, "Saving…")
                fps = export_results(insights, transcription, source_name, OUTPUT_DIR)

            prog.progress(100, "✅ Done!")
            total = time.time() - t0
            st.success(f"🎉 Complete in {total:.0f}s ({total/60:.1f} min)!")

            st.session_state.update(results=insights, transcription=transcription,
                                     file_paths=fps)

        except Exception as exc:
            prog.empty()
            st.session_state.error = (type(exc).__name__, str(exc), traceback.format_exc())

# ── Error display ──────────────────────────────────────────────────────────────
if st.session_state.error:
    t, m, tb = st.session_state.error
    st.error(f"❌ **{t}**: {m}")
    with st.expander("🔍 Full traceback"):
        st.code(tb, language="python")

# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.results:
    st.markdown("---")
    st.markdown('<div style="font-family:\'Syne\',sans-serif;font-size:1.4rem;font-weight:800;color:#f5a623;margin-bottom:1rem;">📊 Analysis Results</div>', unsafe_allow_html=True)

    tr   = st.session_state.transcription
    segs = tr.get("segments", [])
    txt  = tr.get("text", "")
    lang = tr.get("language","?").upper()
    dur  = segs[-1]["end"] if segs else 0

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Language", lang)
    c2.metric("Words", f"{len(txt.split()):,}")
    c3.metric("Segments", f"{len(segs)}")
    c4.metric("Duration", fmt_ts(dur))

    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)

    tab_ai, tab_tr, tab_dl = st.tabs(["🤖  AI Analysis","📄  Transcript","⬇️  Download"])

    with tab_ai:
        st.markdown(f'<div class="result-box">{st.session_state.results}</div>', unsafe_allow_html=True)

    with tab_tr:
        if segs:
            md = "\n\n".join(f"**[{fmt_ts(s['start'])}]**  {s['text'].strip()}" for s in segs)
            st.markdown(f'<div class="result-box">{md}</div>', unsafe_allow_html=True)
        else:
            st.text_area("Transcript", txt, height=400, label_visibility="collapsed")

    with tab_dl:
        st.markdown("Your analysis has been saved. Click to download:", unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        fp = st.session_state.file_paths
        with d1:
            if fp and os.path.exists(fp["md"]):
                with open(fp["md"],"rb") as f:
                    st.download_button("📄  Markdown Report (.md)", f.read(),
                                        os.path.basename(fp["md"]), "text/markdown",
                                        use_container_width=True)
        with d2:
            if fp and os.path.exists(fp["txt"]):
                with open(fp["txt"],"rb") as f:
                    st.download_button("📝  Plain Text (.txt)", f.read(),
                                        os.path.basename(fp["txt"]), "text/plain",
                                        use_container_width=True)
        with d3:
            if fp and os.path.exists(fp["json"]):
                with open(fp["json"],"rb") as f:
                    st.download_button("🗂️  Transcript JSON (.json)", f.read(),
                                        os.path.basename(fp["json"]), "application/json",
                                        use_container_width=True)

        st.markdown("---")
        with st.expander("📋 Copy raw transcript"):
            st.text_area("", txt, height=200, label_visibility="collapsed")
