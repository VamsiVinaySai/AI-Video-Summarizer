# AI-Video-Summarizer
Transcribes any video and generates an Executive Summary, Key Moments &amp; a Comprehension Quiz.
<img width="807" height="260" alt="Screenshot 2026-04-13 093606" src="https://github.com/user-attachments/assets/3c1fad35-8592-4a9e-9b62-1c909dac26ed" />
<img width="604" height="309" alt="Screenshot 2026-04-13 093615" src="https://github.com/user-attachments/assets/30917813-3796-4d76-9734-0b81844f9ae3" />
<img width="663" height="137" alt="Screenshot 2026-04-13 093622" src="https://github.com/user-attachments/assets/02788f3b-b2cb-49e9-ac8e-d8ba1cd77268" />
<img width="687" height="140" alt="Screenshot 2026-04-13 094117" src="https://github.com/user-attachments/assets/7b2de0c9-2f9b-4551-bd71-4870a8a060c8" />
<img width="1669" height="754" alt="Screenshot 2026-04-13 094147" src="https://github.com/user-attachments/assets/f7586ff2-3887-4934-82a9-ab6bbd5408c3" />
<img width="840" height="670" alt="Screenshot 2026-04-13 094153" src="https://github.com/user-attachments/assets/407f4b17-96aa-434d-9cc6-832916e85c37" />
<img width="815" height="660" alt="Screenshot 2026-04-13 094200" src="https://github.com/user-attachments/assets/ba8bac83-7935-4e7f-8b00-f6e89503e28a" />
<img width="857" height="506" alt="Screenshot 2026-04-13 094209" src="https://github.com/user-attachments/assets/5f83c24c-2465-41be-9ab8-96d00662ba89" />
<img width="1271" height="657" alt="Screenshot 2026-04-13 094225" src="https://github.com/user-attachments/assets/efcd7d61-6be5-4cec-aca8-3a651315a96f" />
<img width="1266" height="669" alt="Screenshot 2026-04-13 094236" src="https://github.com/user-attachments/assets/8a012e1d-9200-407c-96a3-1269fac9753e" />
<img width="1315" height="631" alt="Screenshot 2026-04-13 094251" src="https://github.com/user-attachments/assets/427ce1c1-069c-4473-80f2-a9184f9478dc" />
<img width="1182" height="495" alt="Screenshot 2026-04-13 094304" src="https://github.com/user-attachments/assets/89ae5b0b-3c18-46ed-82dd-2d75be6d4ae3" />
<img width="1034" height="334" alt="Screenshot 2026-04-13 094315" src="https://github.com/user-attachments/assets/1ab7d364-e058-42f5-b4f9-66087f876744" />
## 🚀 What It Does
Upload any video file (MP4, MKV, AVI, MOV, WebM) and the app will:
1. **Extract audio** using FFmpeg
2. **Transcribe speech** using OpenAI Whisper (local, runs on CPU or GPU)
3. **Generate AI insights** using Google Gemini, including:
   - 📋 Executive Summary (150–200 words)
   - 🔑 Key Moments with timestamps
   - 📌 Main Topics Covered
   - 💡 Key Takeaways
   - ❓ 5-question Comprehension Quiz with answer key
   - 📊 Content metadata (type, level, subject)
4. **Export** results as Markdown, plain text, and JSON

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Speech-to-Text | [OpenAI Whisper](https://github.com/openai/whisper) (local, free) |
| AI Summarization | [Google Gemini 2.5 Flash](https://ai.google.dev/) (free API) |
| Web UI | [Streamlit](https://streamlit.io/) |
| Audio Processing | FFmpeg + yt-dlp |
| Deployment | Hugging Face Spaces (free CPU) |

---

## 📸 How to Use

### Option A — Live Web App (Hugging Face Spaces)
1. Go to **[Your Live Demo](https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME)**
2. Add your free [Gemini API key] in the sidebar
3. Upload a video file (MP4, MKV, AVI, MOV, WebM)
4. Click **Analyse Video**
5. Download your report (Markdown / TXT / JSON)

### Option B — Google Colab Notebook
1. Click **Open in Colab** badge above
2. Add your `GEMINI_API_KEY` to Colab Secrets
3. Run all cells in order (Cell 1 → Cell 5)
4. View results and download files in Cell 6

### Option C — Run Locally
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install -r requirements.txt
streamlit run app.py
```

---


## 📁 Project Structure

```
├── app.py                          # Streamlit web app (HF Spaces)
├── AI_Video_Summarizer_FINAL.ipynb # Google Colab notebook
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## ⚙️ Key Design Decisions

- **Whisper runs locally** — no external API calls for transcription, fully private
- **Gemini free tier** — uses `gemini-2.5-flash-lite` by default; falls back to `flash` and `pro` on quota errors
- **No data stored** — all processing is in-memory/temp files, nothing persisted between sessions
- **Modular pipeline** — each step (audio extraction → transcription → AI analysis → export) is an independent function, easy to swap components

---

## 🧩 Limitations

- YouTube URL processing may fail on free-tier cloud servers (YouTube blocks datacenter IPs). **Use the Upload File path for reliable results.**
- Large videos (>1 hour) on CPU can take 30–60 minutes to transcribe. Use `base` or `small` Whisper model for faster results.

---

## 📄 License

MIT License — free to use, modify, and distribute.
