# Tamil Voice-First Subtitle Editor

A local-first Streamlit application for transcribing Tamil audio and video, correcting subtitles by selecting text and speaking a replacement, editing captions, and exporting SubRip (.srt) files.

The application uses local Whisper inference. It does not require an API key, account, or paid speech service. The existing Streamlit UI, command parser, transcription pipeline, subtitle timing, and custom text-selection component are packaged as they are.

## Features

- Local Tamil speech transcription with Faster-Whisper, including word timestamps and short subtitle segmentation.
- Whisper model selection in the application, including Medium.
- Select & Speak: select the subtitle text to replace, speak only the replacement, review the recognized wording and preview, then apply or cancel.
- Advanced Tamil and Tamil-English voice/text commands for corrections, with a review step before changes are applied.
- Colloquial Tamil wording is preserved as recognized or edited by the user.
- Direct subtitle editing, correction preview, and confirmation.
- Undo and Redo.
- UTF-8 SubRip (.srt) export.
- Temporary voice-command Debug Mode for local recognition and parser diagnostics.
- No paid API integration or secret configuration.

## Architecture

| Part | Responsibility |
| --- | --- |
| app.py | Streamlit user interface, session state, correction review, confirmation, Undo/Redo, and export |
| transcriber.py | Local Whisper model loading and audio/video transcription with word timestamps |
| command_parser.py | Tamil, conversational Tamil, English, and mixed-language correction command parsing |
| subtitle_segmenter.py | Groups timestamped words into subtitle lines |
| srt_utils.py | Subtitle data and SRT formatting |
| selection_correction.py | Safe selected-text replacement and selection boundary handling |
| components/selectable_subtitle/frontend/index.html | Local browser component for subtitle editing and text selection |

Faster-Whisper runs with CPU int8 in the baseline container. The transcriber selects CUDA only when a CUDA-capable PyTorch installation is present and available; the project requirements do not install PyTorch or CUDA. Faster-Whisper documents the CPU int8 configuration as a supported usage mode. [Faster-Whisper documentation](https://github.com/SYSTRAN/faster-whisper)

Audio/video decoding uses the project's existing PyAV dependency. Faster-Whisper states that PyAV wheels bundle the FFmpeg libraries, so a system FFmpeg executable is not required by Faster-Whisper itself. The image also installs the ffmpeg command-line utility for general media tooling and diagnosis. [Faster-Whisper requirements](https://github.com/SYSTRAN/faster-whisper#requirements)

## Run with Docker

### Requirements and first-run notes

- Docker Desktop, or Docker Engine with the Docker Compose plugin.
- An internet connection the first time a selected Whisper model is loaded. Model files are downloaded from the public Hugging Face model hub; no API key or Hugging Face login is required.
- Several gigabytes of free disk space for the image and model cache. Reserve about 5 GB or more for the image and the first Medium model cache; extra models use additional cache space.
- For CPU transcription with Medium, plan for at least 8 GB of system RAM and preferably 16 GB. Memory and runtime depend on the selected model, audio length, and other applications. CPU transcription can take longer than the media duration.

The image does not download model weights during its build. The selected model is downloaded when it is first used, and the Compose named volume whisper_model_cache keeps the cache across container rebuilds. The Streamlit page can become available before the first model download finishes.

### One-command startup

From the project directory, run:

\`\`\`sh
docker compose up --build
\`\`\`

Open [http://localhost:8501](http://localhost:8501). Compose publishes the application on port 8501, and Streamlit listens on 0.0.0.0 inside the container. The command stays attached to the server logs; press Ctrl+C to stop it.

No .env file is required. To change the host-side port, copy .env.example to .env and change HOST_PORT (for example, 8502), then open http://localhost:8502.

To start the already-built container in the background, use docker compose up -d. View logs with docker compose logs -f app, and stop it with docker compose down. The model cache remains in its named volume after down. Removing that volume with docker compose down -v also deletes the downloaded model cache.

## Use the application

1. Start the app with Docker Compose and open the URL above.
2. Upload a supported audio or video file, choose a Whisper model, and start Tamil transcription. The first use of that model downloads its weights.
3. Review and edit the generated subtitle lines. Existing timestamps and segmentation are retained when editing text.
4. In the default Select & Speak correction mode, select the incorrect word or phrase in a subtitle, record only the replacement, inspect the recognized text and correction preview, then choose Apply or Cancel.
5. Use Advanced commands for conversational Tamil or Tamil-English instructions. Check the command interpretation and preview before applying a change. Enable Debug Mode temporarily when inspecting local voice recognition or parser diagnostics.
6. Use Undo or Redo as needed and download the UTF-8 SRT export.

The built-in Streamlit audio-input widget records in the browser and returns the recording to the Streamlit app. Allow microphone access when the browser asks. For remote deployment, browsers generally require a secure HTTPS origin to grant microphone access; localhost is treated as a secure development origin by modern browsers. [Streamlit audio input](https://docs.streamlit.io/develop/api-reference/widgets/st.audio_input), [browser microphone permissions](https://docs.streamlit.io/knowledge-base/using-streamlit/enable-camera)

The text-selection interface is a local custom component copied into the image. No component build tool, external frontend service, or network-hosted selection script is needed.

## Local development and tests

The application tests use Python's standard unittest runner. Dependencies are listed in requirements.txt.

Windows PowerShell:

\`\`\`powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
python -m unittest discover -s tests -v
\`\`\`

macOS/Linux:

\`\`\`sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
python -m unittest discover -s tests -v
\`\`\`

## Limitations

- Tamil recognition quality depends on the recording, speaker, background noise, accent, and degree of Tamil-English code-switching. Review recognized text before applying a correction.
- Medium-model CPU transcription is compute-intensive and can be slow. Choose a smaller model in the UI when the machine has limited resources.
- A first-use model download needs outbound internet access. After a model is cached, it can be reused from the persistent volume.
- Microphone recording depends on browser permission and device availability. The container cannot grant browser microphone permission.
- This Compose setup targets a CPU-only local prototype. It does not configure NVIDIA GPU passthrough.
- The application is intended for local use and does not add authentication or TLS termination. Add those at an appropriate reverse proxy before exposing it to an untrusted network.

## Troubleshooting

| Symptom | Suggested check |
| --- | --- |
| docker compose is not recognized | Install or enable Docker Desktop/Engine and its Compose plugin, then reopen the terminal. |
| Port 8501 is already in use | Set HOST_PORT=8502 in .env (copy .env.example first) and open http://localhost:8502. |
| Model download fails or stalls | Check outbound internet access to Hugging Face, proxy/firewall rules, and free disk space; retry after connectivity is restored. |
| Container exits or reports a missing package | Run docker compose logs --no-log-prefix app and rebuild with docker compose up --build. |
| Transcription is slow or memory runs low | Try a smaller model, shorten the media, close other memory-heavy applications, or use a machine with more RAM. |
| Microphone button is unavailable | Check the browser's site microphone permission and whether another application is using the device. |
| Custom text selection does not load | Confirm the project was built from its root directory and that components/selectable_subtitle/frontend/index.html is present; rebuild the image. |

## Public-release hygiene

The repository ignore rules exclude local virtual environments, backups, caches, credentials, model binaries, user recordings, and generated subtitle files. .env.example contains only an optional host-port setting. Review any new files and sample media before publishing a public repository; do not commit .env, Streamlit secrets, personal recordings, or downloaded model files.
