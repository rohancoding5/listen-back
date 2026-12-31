import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import audio

CACHE = Path(os.environ.get("LISTEN_BACK_CACHE", Path.home() / ".cache" / "listen-back"))
HELP = """Nothing on this computer can turn speech into words yet. Any one of these works:

  macOS 26 or newer   xcode-select --install
  any computer        pip install faster-whisper
  whisper.cpp         set LISTEN_BACK_MODEL to the path of a ggml model file

You can also pass words from another tool with --words words.json."""


def mac_ready():
    if platform.system() != "Darwin" or not shutil.which("swiftc"):
        return False
    return int((platform.mac_ver()[0] or "0").split(".")[0]) >= 26


def mac_program(file="apple_words.swift"):
    source = Path(__file__).with_name(file)
    name = CACHE / f"{source.stem.replace('_', '-')}-{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}"
    if not name.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        draft = name.with_suffix(f".{os.getpid()}")
        build = subprocess.run(
            ["swiftc", "-O", "-parse-as-library", str(source), "-o", str(draft)], capture_output=True, text=True
        )
        if build.returncode:
            audio.stop("Could not build the Mac helper.\n" + build.stderr[-800:])
        draft.replace(name)
    return name


def from_mac(paths, language, install=False):
    run = subprocess.run(
        [str(mac_program()), language, *map(str, paths)] + (["--install"] if install else []), capture_output=True, text=True
    )
    if run.returncode:
        audio.stop("The Mac speech helper failed.\n" + run.stderr[-800:])
    answers = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
    if answers and answers[0].get("error") == "missing":
        audio.stop(f"Your Mac has not downloaded its speech model for {language}. Run: python3 listen.py setup --language {language}")
    if answers and answers[0].get("error"):
        audio.stop(f"Your Mac cannot transcribe {language}.")
    return [a["words"] for a in answers]


def from_whisper_cpp(paths, language, model):
    run = subprocess.run(
        ["whisper-cli", "-m", model, "-l", language.split("-")[0], "-ojf", "-np", *map(str, paths)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    results = [Path(f"{p}.json") for p in paths]
    if run.returncode or not all(r.exists() for r in results):
        audio.stop("whisper-cli failed.\n" + run.stderr[-800:])
    return [parse(json.loads(r.read_text(errors="replace"))) for r in results]


def from_faster_whisper(paths, language):
    from faster_whisper import WhisperModel

    model = WhisperModel(os.environ.get("LISTEN_BACK_WHISPER", "small.en"), device="cpu", compute_type="int8")
    results = []
    for path in paths:
        parts, _ = model.transcribe(str(path), language=language.split("-")[0], word_timestamps=True)
        results.append(
            [{"word": w.word.strip(), "start": w.start, "end": w.end, "sure": w.probability} for p in parts for w in p.words]
        )
    return results


def parse(data):
    if isinstance(data, dict) and "transcription" in data:
        words = []
        for part in data["transcription"]:
            for token in part.get("tokens", []):
                text = token["text"]
                if text.startswith("[_") or not text.strip():
                    continue
                start, end = token["offsets"]["from"] / 1000, token["offsets"]["to"] / 1000
                if words and not text.startswith(" "):
                    words[-1]["word"] += text
                    words[-1]["end"] = end
                    words[-1]["sure"] = min(words[-1]["sure"], token.get("p", 1))
                else:
                    words.append({"word": text.strip(), "start": start, "end": end, "sure": token.get("p", 1)})
        return [w for w in words if any(c.isalnum() for c in w["word"])]
    if isinstance(data, dict) and "segments" in data:
        data = [w for part in data["segments"] for w in part.get("words", [])]
    if isinstance(data, dict):
        data = data.get("words", [])
    words = []
    for item in data:
        text = str(item.get("word", item.get("text", ""))).strip()
        if text and "start" in item and "end" in item:
            sure = item.get("sure", item.get("probability", item.get("confidence", item.get("score", 1))))
            words.append({"word": text, "start": float(item["start"]), "end": float(item["end"]), "sure": float(sure)})
    return words


def ready():
    if (os.environ.get("LISTEN_BACK_MODEL") and shutil.which("whisper-cli")) or mac_ready():
        return True
    return importlib.util.find_spec("faster_whisper") is not None


def hear_all(sounds, language="en-US"):
    with tempfile.TemporaryDirectory() as folder:
        clips = [Path(folder) / f"clip{i}.wav" for i in range(len(sounds))]
        for clip, sound in zip(clips, sounds):
            audio.save(clip, sound)
        model = os.environ.get("LISTEN_BACK_MODEL")
        if model and shutil.which("whisper-cli"):
            return from_whisper_cpp(clips, language, model), "whisper.cpp"
        if mac_ready():
            return from_mac(clips, language), "the Mac's own speech recognition"
        try:
            return from_faster_whisper(clips, language), "faster-whisper"
        except ImportError:
            audio.stop(HELP)


def saved(path):
    words = parse(json.loads(Path(path).read_text(encoding="utf-8")))
    if not words:
        audio.stop(f"Found no timed words in {path}.")
    return words
