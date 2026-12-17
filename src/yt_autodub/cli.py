from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from yt_autodub.audio_mixer import mix_audio_tracks, mux_video_audio, probe_duration
from yt_autodub.config import load_glossary, load_languages, load_settings, resolve_episode_dir
from yt_autodub.ollama_client import OllamaClient
from yt_autodub.pipeline import EpisodeJobSpec, execute_episode_pipeline
from yt_autodub.resolve_bridge import build_export_stems_script, build_import_localized_script
from yt_autodub.review_board import build_review_board, create_review_server, find_free_port, get_lan_ipv4_addresses
from yt_autodub.srt_translator import translate_srt_file
from yt_autodub.subtitle_aligner import regenerate_subtitles
from yt_autodub.thumbnail_localizer import (
    extract_thumbnail_text,
    load_thumbnail_template,
    render_thumbnail,
    transcreate_thumbnail_copy,
)
from yt_autodub.tts_dubber import dub_language_segments, dub_multi_language
from yt_autodub.youtube_sync import (
    get_youtube_service,
    parse_video_id,
    pull_caption_srt_api,
    pull_caption_srt_ytdlp,
    pull_video_metadata,
    push_caption_srt,
    push_localized_metadata,
    upload_video_draft,
)
from yt_autodub.yt_copy_translator import YouTubeMetadata, load_yt_metadata, translate_yt_copy

app = typer.Typer(help="PublishDeck: Automated YouTube multilingual dubbing & localization CLI")
console = Console()


def _parse_targets(targets: str, available: dict[str, object]) -> list[str]:
    codes = [t.strip() for t in targets.split(",") if t.strip()]
    unknown = [c for c in codes if c not in available]
    if unknown:
        raise typer.BadParameter(f"Unknown language code(s): {unknown}. Available: {list(available.keys())}")
    return codes


@app.command("check-env")
def check_env(
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Verify Ollama, D:\\OllamaModels, FFmpeg, yt-dlp, D:\\VoiceRTX, and language configs."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)

    table = Table(title="PublishDeck Environment Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    ollama_models_env = os.environ.get("OLLAMA_MODELS", "")
    models_dir = Path(settings.paths.ollama_models_dir)
    if ollama_models_env and models_dir.exists():
        table.add_row("OLLAMA_MODELS", "[green]OK[/green]", f"{ollama_models_env} (exists)")
    else:
        table.add_row("OLLAMA_MODELS", "[yellow]WARN[/yellow]", f"env='{ollama_models_env}', dir_exists={models_dir.exists()}")

    try:
        with OllamaClient(settings.ollama) as client:
            models = client.list_models()
            has_primary = any(m == settings.ollama.model or m.startswith(settings.ollama.model + ":") for m in models)
            status = "[green]OK[/green]" if has_primary else "[yellow]MISSING MODEL[/yellow]"
            table.add_row("Ollama API", status, f"Primary={settings.ollama.model}, installed={models}")
    except Exception as exc:
        table.add_row("Ollama API", "[red]FAIL[/red]", str(exc))

    for tool in ("ffmpeg", "ffprobe", "yt-dlp"):
        found = shutil.which(tool)
        if found:
            table.add_row(tool, "[green]OK[/green]", found)
        else:
            table.add_row(tool, "[red]NOT FOUND[/red]", "Not in PATH")

    vrtx = Path(settings.voice_rtx.root)
    qwen_py = vrtx / "env" / "Scripts" / "python.exe"
    omni_py = vrtx / "omni_env" / "Scripts" / "python.exe"
    vrtx_ok = qwen_py.exists() and omni_py.exists()
    table.add_row(
        "VoiceRTX",
        "[green]OK[/green]" if vrtx_ok else "[red]FAIL[/red]",
        f"qwen={qwen_py.exists()}, omni={omni_py.exists()} ({vrtx})",
    )

    table.add_row(
        "Languages",
        "[green]OK[/green]",
        f"{len(langs.languages)} configured: {', '.join(langs.languages.keys())}",
    )
    console.print(table)


@app.command("translate-srt")
def translate_srt_cmd(
    srt_path: Path = typer.Argument(..., exists=True, help="Source SRT file"),
    source: str = typer.Option("zh", help="Source language code"),
    targets: str = typer.Option("en,ja,ko,es", help="Comma-separated target language codes"),
    out: Path = typer.Option(Path("samples/out"), help="Output directory"),
    glossary: Path | None = typer.Option(None, help="Optional glossary.json path"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
    unload: bool = typer.Option(True, "--unload/--no-unload", help="Unload Ollama model after completion"),
) -> None:
    """Translate an SRT file into one or more target languages."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    glossary_obj = load_glossary(glossary)
    target_codes = _parse_targets(targets, langs.languages)

    with OllamaClient(settings.ollama) as client:
        for code in target_codes:
            cfg = langs.languages[code]
            srt_out, seg_out = translate_srt_file(
                srt_path=srt_path,
                source_lang=source,
                target_lang_code=code,
                target_cfg=cfg,
                client=client,
                glossary=glossary_obj,
                chunk_size=settings.srt.chunk_size,
                context_window=settings.srt.context_window,
                out_dir=out,
            )
            console.print(f"[green]✓[/green] [{code}] -> {srt_out} & {seg_out}")
        if unload:
            client.unload()
            console.print(f"[cyan]Unloaded {settings.ollama.model} from VRAM[/cyan]")


@app.command("translate-meta")
def translate_meta_cmd(
    meta_path: Path = typer.Argument(..., exists=True, help="Source YouTube metadata JSON"),
    source: str = typer.Option("zh", help="Source language code"),
    targets: str = typer.Option("en,ja,ko,es", help="Comma-separated target language codes"),
    out: Path = typer.Option(Path("samples/out"), help="Output directory"),
    glossary: Path | None = typer.Option(None, help="Optional glossary.json path"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
    unload: bool = typer.Option(True, "--unload/--no-unload", help="Unload Ollama model after completion"),
) -> None:
    """Translate and validate YouTube metadata JSON into target languages."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    glossary_obj = load_glossary(glossary)
    source_meta = load_yt_metadata(meta_path)
    target_codes = _parse_targets(targets, langs.languages)
    out.mkdir(parents=True, exist_ok=True)

    with OllamaClient(settings.ollama) as client:
        for code in target_codes:
            cfg = langs.languages[code]
            translated = translate_yt_copy(
                source=source_meta,
                source_lang=source,
                target_lang_code=code,
                target_cfg=cfg,
                client=client,
                glossary=glossary_obj,
            )
            out_file = out / f"meta_yt_{code}.json"
            out_file.write_text(
                json.dumps(translated.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            console.print(f"[green]✓[/green] [{code}] -> {out_file}")
        if unload:
            client.unload()
            console.print(f"[cyan]Unloaded {settings.ollama.model} from VRAM[/cyan]")


@app.command("unload-llm")
def unload_llm_cmd(
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
) -> None:
    """Immediately unload the configured Ollama model from VRAM."""
    settings = load_settings(settings_path)
    with OllamaClient(settings.ollama) as client:
        client.unload()
    console.print(f"[cyan]Unloaded {settings.ollama.model}[/cyan]")


@app.command("dub")
def dub_cmd(
    segments_json: Path = typer.Argument(..., exists=True, help="segments_<lang>.json from translate-srt"),
    lang: str = typer.Option(..., help="Target language code (e.g. en, ja)"),
    master_duration: float = typer.Option(..., help="Exact master video duration in seconds"),
    out: Path = typer.Option(Path("samples/phase2_out"), help="Output directory"),
    condense: bool = typer.Option(True, "--condense/--no-condense", help="Condense >1.25x overtime lines via Ollama"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Synthesize dubbed audio via VoiceRTX with 3-tier duration self-healing."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    if lang not in langs.languages:
        raise typer.BadParameter(f"Unknown language code: {lang}")
    with OllamaClient(settings.ollama) as client:
        dub_wav, manifest = dub_language_segments(
            segments_path=segments_json,
            lang_code=lang,
            lang_cfg=langs.languages[lang],
            settings=settings,
            master_duration=master_duration,
            out_dir=out / lang,
            ollama_client=client if condense else None,
            condense_overtime=condense,
        )
    console.print(f"[green]✓[/green] [{lang}] -> {dub_wav} & {manifest}")


@app.command("align-srt")
def align_srt_cmd(
    dub_wav: Path = typer.Argument(..., exists=True, help="Aligned dubbed WAV"),
    manifest_json: Path = typer.Argument(..., exists=True, help="dub_manifest_<lang>.json"),
    lang: str = typer.Option(..., help="Target language code"),
    master_duration: float = typer.Option(..., help="Exact master video duration in seconds"),
    out: Path = typer.Option(Path("samples/phase2_out"), help="Output directory"),
    forced_align: bool = typer.Option(True, "--forced-align/--anchor-only", help="Use MMS_FA forced alignment"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Regenerate final_<lang>.srt and .vtt from newly dubbed audio."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    if lang not in langs.languages:
        raise typer.BadParameter(f"Unknown language code: {lang}")
    srt_out, vtt_out = regenerate_subtitles(
        dub_wav=dub_wav,
        manifest_path=manifest_json,
        lang_code=lang,
        lang_cfg=langs.languages[lang],
        settings=settings,
        master_duration=master_duration,
        out_dir=out / lang,
        use_forced_aligner=forced_align,
    )
    console.print(f"[green]✓[/green] [{lang}] -> {srt_out} & {vtt_out}")


@app.command("mix")
def mix_cmd(
    dub_wav: Path = typer.Argument(..., exists=True, help="Aligned dubbed WAV"),
    master_video: Path = typer.Option(..., exists=True, help="Silent or master MP4 video"),
    lang: str = typer.Option(..., help="Target language code"),
    out: Path = typer.Option(Path("samples/phase2_out"), help="Output directory"),
    sfx: Path | None = typer.Option(None, exists=True, help="Optional SFX stem WAV"),
    bgm: Path | None = typer.Option(None, exists=True, help="Optional BGM stem WAV"),
) -> None:
    """Mix dubbed voice + BGM (sidechain ducking) + SFX and losslessly mux with master video."""
    master_dur = probe_duration(master_video)
    lang_dir = out / lang
    mix_wav = mix_audio_tracks(
        dub_wav=dub_wav,
        out_wav=lang_dir / f"final_mix_{lang}.wav",
        master_duration=master_dur,
        sfx_wav=sfx,
        bgm_wav=bgm,
    )
    out_mp4 = mux_video_audio(
        master_video=master_video,
        mix_wav=mix_wav,
        out_mp4=lang_dir / f"final_{lang}.mp4",
        master_duration=master_dur,
    )
    console.print(f"[green]✓[/green] [{lang}] -> {mix_wav} & {out_mp4} (T_master={master_dur:.3f}s)")


@app.command("run-phase2")
def run_phase2_cmd(
    srt_path: Path = typer.Argument(..., exists=True, help="Source SRT file"),
    source: str = typer.Option("zh", help="Source language code"),
    targets: str = typer.Option("en,ja", help="Comma-separated target language codes"),
    master_video: Path = typer.Option(..., exists=True, help="Master MP4 video"),
    sfx: Path | None = typer.Option(None, exists=True, help="Optional SFX stem WAV"),
    bgm: Path | None = typer.Option(None, exists=True, help="Optional BGM stem WAV"),
    out: Path = typer.Option(Path("samples/phase2_out"), help="Output directory"),
    glossary: Path | None = typer.Option(None, help="Optional glossary.json path"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """End-to-end Phase 2: Translate -> Unload LLM -> Dub (VoiceRTX) -> Align SRT (MMS_FA) -> Mix & Mux."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    glossary_obj = load_glossary(glossary)
    target_codes = _parse_targets(targets, langs.languages)
    master_dur = probe_duration(master_video)
    console.print(f"[cyan]Master video duration: {master_dur:.3f}s[/cyan]")

    segments_by_lang: dict[str, Path] = {}
    with OllamaClient(settings.ollama) as client:
        for code in target_codes:
            lang_dir = out / code
            _, seg_out = translate_srt_file(
                srt_path=srt_path,
                source_lang=source,
                target_lang_code=code,
                target_cfg=langs.languages[code],
                client=client,
                glossary=glossary_obj,
                chunk_size=settings.srt.chunk_size,
                context_window=settings.srt.context_window,
                out_dir=lang_dir,
            )
            segments_by_lang[code] = seg_out
            console.print(f"[green]✓[/green] Translated [{code}] -> {seg_out}")
        client.unload()
        console.print(f"[cyan]Unloaded {settings.ollama.model} from VRAM[/cyan]")

        dub_outputs = dub_multi_language(
            segments_by_lang=segments_by_lang,
            languages=langs.languages,
            settings=settings,
            master_duration=master_dur,
            out_dir=out,
            ollama_client=client,
            condense_overtime=True,
        )

    for code, (dub_wav, manifest_path) in dub_outputs.items():
        lang_dir = out / code
        srt_out, vtt_out = regenerate_subtitles(
            dub_wav=dub_wav,
            manifest_path=manifest_path,
            lang_code=code,
            lang_cfg=langs.languages[code],
            settings=settings,
            master_duration=master_dur,
            out_dir=lang_dir,
            use_forced_aligner=True,
        )
        mix_wav = mix_audio_tracks(
            dub_wav=dub_wav,
            out_wav=lang_dir / f"final_mix_{code}.wav",
            master_duration=master_dur,
            sfx_wav=sfx,
            bgm_wav=bgm,
        )
        out_mp4 = mux_video_audio(
            master_video=master_video,
            mix_wav=mix_wav,
            out_mp4=lang_dir / f"final_{code}.mp4",
            master_duration=master_dur,
        )
        console.print(f"[green]✓[/green] [{code}] Done -> {out_mp4}, {srt_out}, {vtt_out}")


@app.command("resolve-script")
def resolve_script_cmd(
    action: str = typer.Argument(..., help="'export' or 'import'"),
    out_dir: str = typer.Option("projects/export", help="Export directory (for export)"),
    lang: str = typer.Option("en", help="Language code (for import)"),
    dub: str = typer.Option("", help="Dubbed WAV path (for import)"),
    srt_file: str = typer.Option("", help="Aligned SRT path (for import)"),
) -> None:
    """Print a ready-to-run DaVinci Resolve 21.2.1 Python script for MCP run_script_unsafe."""
    if action == "export":
        typer.echo(build_export_stems_script(out_dir))
    elif action == "import":
        if not dub or not srt_file:
            raise typer.BadParameter("--dub and --srt-file are required for 'import'")
        typer.echo(build_import_localized_script(lang, dub, srt_file))
    else:
        raise typer.BadParameter("action must be 'export' or 'import'")


@app.command("localize-thumb")
def localize_thumb_cmd(
    base_image: Path = typer.Argument(..., exists=True, help="Textless base thumbnail image"),
    template: Path = typer.Option(Path("config/thumbnail_template.example.yaml"), exists=True, help="Template YAML"),
    copy_json: Path = typer.Option(..., exists=True, help="Source slot copy JSON"),
    source: str = typer.Option("zh", help="Source language code"),
    targets: str = typer.Option("zh,en,ja,ko,es", help="Comma-separated target language codes"),
    out: Path = typer.Option(Path("samples/phase3_out"), help="Output directory"),
    glossary: Path | None = typer.Option(None, help="Optional glossary.json path"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
    unload: bool = typer.Option(True, "--unload/--no-unload", help="Unload Ollama model after transcreation"),
) -> None:
    """Transcreate thumbnail copy via Ollama and render 1280x720 PNGs for each target language."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    glossary_obj = load_glossary(glossary)
    tmpl = load_thumbnail_template(template)
    source_slots = json.loads(copy_json.read_text(encoding="utf-8"))
    target_codes = _parse_targets(targets, langs.languages)

    localized_by_lang: dict[str, dict[str, str]] = {}
    need_llm = any(c != source for c in target_codes)
    if need_llm:
        with OllamaClient(settings.ollama) as client:
            for code in target_codes:
                localized_by_lang[code] = transcreate_thumbnail_copy(
                    source_slots=source_slots,
                    source_lang=source,
                    target_lang_code=code,
                    target_cfg=langs.languages[code],
                    template=tmpl,
                    client=client,
                    glossary=glossary_obj,
                )
            if unload:
                client.unload()
                console.print(f"[cyan]Unloaded {settings.ollama.model} from VRAM[/cyan]")
    else:
        for code in target_codes:
            localized_by_lang[code] = source_slots

    for code in target_codes:
        lang_dir = out / code
        lang_dir.mkdir(parents=True, exist_ok=True)
        copy_out = lang_dir / f"thumb_copy_{code}.json"
        copy_out.write_text(json.dumps(localized_by_lang[code], ensure_ascii=False, indent=2), encoding="utf-8")
        png_out = render_thumbnail(
            base_image=base_image,
            slot_texts=localized_by_lang[code],
            template=tmpl,
            lang_code=code,
            lang_cfg=langs.languages[code],
            out_png=lang_dir / f"thumb_{code}.png",
        )
        console.print(f"[green]✓[/green] [{code}] -> {png_out} & {copy_out}")


@app.command("render-thumb")
def render_thumb_cmd(
    base_image: Path = typer.Argument(..., exists=True, help="Textless base thumbnail image"),
    template: Path = typer.Option(Path("config/thumbnail_template.example.yaml"), exists=True, help="Template YAML"),
    copy_json: Path = typer.Option(..., exists=True, help="Slot copy JSON"),
    lang: str = typer.Option(..., help="Target language code"),
    out: Path = typer.Option(..., help="Output PNG path"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Offline render a single localized thumbnail from edited slot copy JSON."""
    langs = load_languages(languages_path)
    if lang not in langs.languages:
        raise typer.BadParameter(f"Unknown language code: {lang}")
    tmpl = load_thumbnail_template(template)
    slots = json.loads(copy_json.read_text(encoding="utf-8"))
    png_out = render_thumbnail(base_image, slots, tmpl, lang, langs.languages[lang], out)
    console.print(f"[green]✓[/green] [{lang}] -> {png_out}")


@app.command("extract-thumb")
def extract_thumb_cmd(
    ref_image: Path = typer.Argument(..., exists=True, help="Reference thumbnail image"),
    template: Path = typer.Option(Path("config/thumbnail_template.example.yaml"), exists=True, help="Template YAML"),
    out: Path = typer.Option(Path("samples/extracted_thumb_copy.json"), help="Output JSON path"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    unload: bool = typer.Option(True, "--unload/--no-unload", help="Unload Ollama model after extraction"),
) -> None:
    """Extract slot copy from an existing thumbnail image using Ollama Vision."""
    settings = load_settings(settings_path)
    tmpl = load_thumbnail_template(template)
    with OllamaClient(settings.ollama) as client:
        extracted = extract_thumbnail_text(ref_image, tmpl, client)
        if unload:
            client.unload()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(extracted, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[green]✓[/green] Extracted -> {out}")


@app.command("yt-pull")
def yt_pull_cmd(
    video_id_or_url: str = typer.Argument(..., help="YouTube video ID or URL"),
    out: Path = typer.Option(Path("projects/yt_pull"), help="Output directory"),
    lang: str = typer.Option("zh", help="Caption language code"),
    use_ytdlp: bool = typer.Option(True, "--use-ytdlp/--use-api", help="Pull captions via yt-dlp or YouTube API"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
) -> None:
    """Pull source SRT (and metadata if using API) from YouTube."""
    settings = load_settings(settings_path)
    vid = parse_video_id(video_id_or_url)
    out.mkdir(parents=True, exist_ok=True)
    if use_ytdlp:
        srt_path = pull_caption_srt_ytdlp(vid, out / "source.srt", lang_code=lang)
        console.print(f"[green]✓[/green] Pulled caption via yt-dlp -> {srt_path}")
    else:
        yt = get_youtube_service(settings.youtube)
        meta = pull_video_metadata(yt, vid, out / "source_meta.json")
        srt_path = pull_caption_srt_api(yt, vid, out / "source.srt", lang_code=lang)
        console.print(f"[green]✓[/green] Pulled API metadata ({meta.title}) & caption -> {srt_path}")


@app.command("yt-push")
def yt_push_cmd(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Publish bundle directory"),
    video_id: str = typer.Option(..., help="Target YouTube video ID or URL"),
    targets: str = typer.Option("en,ja,ko,es", help="Comma-separated language codes"),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Preview payloads without writing to YouTube"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Push localized metadata and final_<lang>.srt captions to an existing YouTube video."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    vid = parse_video_id(video_id)
    target_codes = _parse_targets(targets, langs.languages)

    metas: dict[str, YouTubeMetadata] = {}
    for code in target_codes:
        mpath = bundle_dir / code / f"meta_yt_{code}.json"
        if mpath.exists():
            metas[code] = load_yt_metadata(mpath)

    yt = None if dry_run else get_youtube_service(settings.youtube)
    if metas:
        res_meta = push_localized_metadata(yt, vid, metas, langs.languages, dry_run=dry_run)
        console.print(f"[cyan]Metadata:[/cyan] {json.dumps(res_meta, ensure_ascii=False)}")

    for code in target_codes:
        srt_path = bundle_dir / code / f"final_{code}.srt"
        if srt_path.exists():
            res_cap = push_caption_srt(
                yt, vid, srt_path, langs.languages[code].youtube_code, name=langs.languages[code].name, dry_run=dry_run
            )
            console.print(f"[cyan]Caption [{code}]:[/cyan] {json.dumps(res_cap, ensure_ascii=False)}")


@app.command("yt-upload-draft")
def yt_upload_draft_cmd(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Publish bundle directory"),
    lang: str = typer.Option(..., help="Language code to upload"),
    privacy: str = typer.Option("private", help="YouTube privacyStatus (private/unlisted/public)"),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Preview upload without calling YouTube API"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Upload a localized final_<lang>.mp4 as a private YouTube draft with thumbnail and SRT."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path)
    if lang not in langs.languages:
        raise typer.BadParameter(f"Unknown language code: {lang}")

    lang_dir = bundle_dir / lang
    video_path = lang_dir / f"final_{lang}.mp4"
    meta_path = lang_dir / f"meta_yt_{lang}.json"
    thumb_path = lang_dir / f"thumb_{lang}.png"
    srt_path = lang_dir / f"final_{lang}.srt"
    if not video_path.exists() or not meta_path.exists():
        raise typer.BadParameter(f"Missing final_{lang}.mp4 or meta_yt_{lang}.json in {lang_dir}")

    yt = None if dry_run else get_youtube_service(settings.youtube)
    res = upload_video_draft(
        yt,
        video_path=video_path,
        meta=load_yt_metadata(meta_path),
        thumb_path=thumb_path if thumb_path.exists() else None,
        srt_path=srt_path if srt_path.exists() else None,
        yt_lang_code=langs.languages[lang].youtube_code,
        category_id=settings.youtube.default_category_id,
        privacy_status=privacy,
        dry_run=dry_run,
    )
    console.print(json.dumps(res, ensure_ascii=False, indent=2))


@app.command("build-review")
def build_review_cmd(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Publish bundle directory"),
    source_meta: Path | None = typer.Option(None, help="Optional source YouTube metadata JSON"),
    out: Path | None = typer.Option(None, help="Output HTML path"),
) -> None:
    """Generate a self-contained local HTML review dashboard for a bundle directory."""
    html_path = build_review_board(bundle_dir, source_meta_path=source_meta, out_html=out)
    console.print(f"[green]✓[/green] Review board -> {html_path}")


@app.command("review-serve")
def review_serve_cmd(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Publish bundle directory"),
    host: str = typer.Option("0.0.0.0", help="Bind host (0.0.0.0 for LAN access)"),
    port: int = typer.Option(8788, help="Local/LAN HTTP port"),
) -> None:
    """Serve the bundle directory over LAN/localhost with HTTP Range support for video seeking."""
    server = create_review_server(bundle_dir, host=host, port=port, auto_fallback=True)
    actual_port = server.server_address[1]
    if actual_port != port:
        console.print(f"[yellow]Port {port} is in use; switched to {actual_port}[/yellow]")
    console.print(f"[cyan]Local:[/cyan] http://127.0.0.1:{actual_port}/review_board.html")
    if host == "0.0.0.0":
        for ip in get_lan_ipv4_addresses():
            console.print(f"[green]LAN:[/green]   http://{ip}:{actual_port}/review_board.html")
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


@app.command("web-ui")
def web_ui_cmd(
    host: str = typer.Option("0.0.0.0", help="Bind host (0.0.0.0 for LAN access)"),
    port: int = typer.Option(8788, help="HTTP port"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Launch the full LAN Web Studio UI (upload, queue, channel library, review)."""
    import uvicorn
    from yt_autodub.web_app import create_app

    actual_port = find_free_port(host, port)
    if actual_port != port:
        console.print(f"[yellow]Port {port} is in use; switched to {actual_port}[/yellow]")
    console.print(f"[cyan]Local:[/cyan] http://127.0.0.1:{actual_port}")
    if host == "0.0.0.0":
        for ip in get_lan_ipv4_addresses():
            console.print(f"[green]LAN:[/green]   http://{ip}:{actual_port}")
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    fastapi_app = create_app(settings_path=settings_path, languages_path=languages_path)
    uvicorn.run(fastapi_app, host=host, port=actual_port, log_level="info")


@app.command("run-all")
def run_all_cmd(
    srt_path: Path = typer.Argument(..., exists=True, help="Source SRT file"),
    source: str = typer.Option("zh", help="Source language code"),
    targets: str = typer.Option("en,ja", help="Comma-separated target language codes"),
    master_video: Path = typer.Option(..., exists=True, help="Master MP4 video"),
    meta_json: Path | None = typer.Option(None, exists=True, help="Optional source YouTube metadata JSON"),
    sfx: Path | None = typer.Option(None, exists=True, help="Optional SFX stem WAV"),
    bgm: Path | None = typer.Option(None, exists=True, help="Optional BGM stem WAV"),
    thumb_base: Path | None = typer.Option(None, exists=True, help="Optional textless thumbnail base image"),
    thumb_template: Path = typer.Option(Path("config/thumbnail_template.example.yaml"), help="Thumbnail template YAML"),
    thumb_copy: Path | None = typer.Option(None, exists=True, help="Optional source thumbnail slot copy JSON"),
    glossary: Path | None = typer.Option(None, exists=True, help="Optional glossary.json"),
    out: Path = typer.Option(Path("samples/full_bundle"), help="Output directory (used when --channel/--episode omitted)"),
    output_root: Path | None = typer.Option(None, help="Custom output root (overrides settings.yaml)"),
    channel: str | None = typer.Option(None, help="Channel folder name"),
    episode: str | None = typer.Option(None, help="Episode folder name"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
    languages_path: Path = typer.Option(Path("config/languages.yaml"), help="Path to languages.yaml"),
) -> None:
    """Full end-to-end pipeline: Ollama batch -> unload -> VoiceRTX dub -> MMS_FA SRT -> FFmpeg mix/mux -> Thumbnails -> Review Board."""
    settings = load_settings(settings_path)
    langs = load_languages(languages_path).languages
    target_codes = _parse_targets(targets, langs)

    if channel and episode:
        root = output_root or Path(settings.paths.output_root)
        ep_dir = resolve_episode_dir(root, channel, episode)
    else:
        ep_dir = out

    spec = EpisodeJobSpec(
        episode_dir=ep_dir,
        source_srt=srt_path,
        master_video=master_video,
        source_lang=source,
        targets=target_codes,
        sfx_wav=sfx,
        bgm_wav=bgm,
        meta_json=meta_json,
        thumb_base=thumb_base,
        thumb_template=thumb_template,
        thumb_copy=thumb_copy,
        glossary_path=glossary,
    )
    res = execute_episode_pipeline(
        spec,
        settings,
        langs,
        on_progress=lambda stage, msg: console.print(f"[cyan][{stage}][/cyan] {msg}"),
    )
    console.print(f"[bold green]All done![/bold green] Review board -> {res['review_board']}")


@app.command("setup-models")
def setup_models_cmd(
    models_root: Path = typer.Option(Path(r"D:\PublishDeckModels"), help="Target directory for AI models and runtimes"),
    components: str = typer.Option("qwen,omni,separator,mms", help="Comma-separated components: qwen,omni,separator,mms"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
) -> None:
    """Download and configure local AI models (Qwen3-TTS, OmniVoice, BS-RoFormer, MMS_FA) into models_root."""
    from yt_autodub.model_setup import setup_models

    comps = [c.strip() for c in components.split(",") if c.strip()]
    res = setup_models(models_root=models_root, components=comps, settings_path=settings_path, log=console.print)
    console.print(f"[green]✓[/green] Models configured: {res}")


@app.command("separate-vocals")
def separate_vocals_cmd(
    input_media: Path = typer.Argument(..., exists=True, help="Input video/audio file"),
    out_vo: Path = typer.Option(Path("stem_vo.wav"), help="Output vocals WAV"),
    out_me: Path = typer.Option(Path("stem_me.wav"), help="Output background/M&E WAV"),
    model_name: str | None = typer.Option(None, help="Separator model filename"),
    settings_path: Path = typer.Option(Path("config/settings.yaml"), help="Path to settings.yaml"),
) -> None:
    """Separate vocals and background music/SFX using BS-RoFormer."""
    from yt_autodub.vocal_separator import separate_vocals_and_bgm

    settings = load_settings(settings_path)
    vo, me = separate_vocals_and_bgm(input_media, out_vo, out_me, settings, model_name=model_name)
    console.print(f"[green]✓[/green] Separated -> VO: {vo}, M&E: {me}")


@app.command("resolve-agent")
def resolve_agent_cmd(
    server: str = typer.Option("http://127.0.0.1:8788", help="PublishDeck server URL"),
    agent_id: str | None = typer.Option(None, help="Optional custom agent ID"),
) -> None:
    """Run the lightweight DaVinci Resolve bridge agent for this workstation."""
    from yt_autodub.resolve_agent import run_agent

    run_agent(server, agent_id=agent_id)


if __name__ == "__main__":
    app()
