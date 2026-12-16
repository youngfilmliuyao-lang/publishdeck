# PublishDeck Architecture (`DESIGN.md`)

## Hardware & VRAM Scheduling
- **GPU**: NVIDIA RTX 4090 (22.5 GB usable VRAM)
- **Serial GPU Scheduling Rule**:
  1. **Translation / Copywriting**: Load Ollama (`qwen3.5:27b` or `gemma4:26b`), then immediately unload (`keep_alive: 0`) when done.
  2. **TTS Dubbing (`D:\VoiceRTX`)**: Group target languages by TTS engine (`qwen` batch -> unload -> `omnivoice` batch) to minimize cold starts. Collect any >1.2x overtime segments, unload TTS, batch-condense via Ollama, unload Ollama, and re-dub only overtime segments.
  3. **Forced Alignment & Audio/Video Mux**: Run `ctc-forced-aligner` (~1-2 GB VRAM) to regenerate `final_<lang>.srt` from the newly dubbed audio, then run FFmpeg sidechain ducking, `-14 LUFS` loudnorm, exact `T_master` trim, and `-c:v copy` lossless mux.

## 6-Module Pipeline
1. **Module 1 — Input & Output Hub**
   - **Inputs**:
     - **Mode A (DaVinci Resolve MCP)**: Export silent `master_video.mp4`, `stem_sfx.wav`, `stem_bgm.wav`, `source.srt`, timeline markers (chapters), and exact `T_master` from finalized timeline.
     - **Mode C (YouTube Data API)**: Sync `source.srt`, title, description, and tags for existing videos (with Demucs fallback if stems are unavailable).
     - *(Note: Mode B — importing external raw video/audio/SRT into Resolve to build the initial master timeline — is intentionally excluded.)*
   - **Outputs**:
     - Per-language Publish Bundle (`outputs/<lang>/`: `final_<lang>.mp4`, `dub_aligned_<lang>.wav`, `final_mix_<lang>.wav`, `final_<lang>.srt`, `thumb_<lang>.png`, `meta_yt_<lang>.json`).
     - Optional DaVinci Resolve MCP round-trip import of dubbed audio, video, and `final_<lang>.srt` into a localized timeline.
     - YouTube Data API upload (captions + localized metadata / draft upload).
2. **Module 2 — Structured SRT Translation**
   - Chunked JSON translation (`chunk_size: 25`, `context_window: 3`) with per-cue `duration_sec` hints, `glossary.json`, and `pronunciation_map` (applied only to `tts_text`, keeping `subtitle_text` clean).
3. **Module 3 — YouTube Copy Localization**
   - Localizes title (`<= 100` chars), description (`<= 5000` chars, preserving all chapter timestamps and URLs verbatim), and tags (`<= 500` chars total) with automatic validation and retry.
4. **Module 4 — Thumbnail Localization**
   - Template-based 1280x720 PNG rendering using textless base art + language-specific fonts.
5. **Module 5 — VoiceRTX Dubbing, 3-Tier Duration Self-Healing & Forced Alignment**
   - Calls `D:\VoiceRTX` (`env` for Qwen3-TTS, `omni_env` for OmniVoice).
   - 3-tier alignment: `<= 1.0x` direct placement; `1.0x-1.2x` native speed (OmniVoice) or `rubberband`/`atempo` (Qwen); `> 1.2x` batch-condensed by Ollama and re-dubbed.
   - Regenerates `final_<lang>.srt` from `dub_aligned_<lang>.wav` using `ctc-forced-aligner` so subtitles match spoken audio to the millisecond with zero ASR typos.
6. **Module 6 — Audio Mix & Lossless Master Mux**
   - FFmpeg `sidechaincompress` BGM ducking + SFX mix + `-14 LUFS / -1 dBTP` `loudnorm` + `apad`/`atrim=0:T_master` + `-c:v copy` mux.
