import csv
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import audio
import hearing

WINDOW = 2.0
FAMILIES = [
    ("silence", r"^silence$"),
    ("vague", r"^(animal|domestic animals|livestock|wild animals|sound effect|inside|outside|vehicle|noise|environmental noise|static|mechanisms|tools|echo|"
     r"reverberation|human sounds|hands|surface contact|speech synthesizer|domestic sounds|alarm|sine wave|chirp tone|white noise|pink noise|mains hum|"
     r"hum|sampler|wood|glass|liquid|generic impact sounds|whack|cacophony|field recording|roar|arrow|rumble|vibration|harmonic|distortion)$"),
    ("singing", r"singing$|^rapping|yodel|humming|chant|choir|mantra|vocal music|a capella|beatboxing"),
    ("speech", r"speech|whisper|^shout|children shouting|^yell|babbl|chatter|conversation|narration|monologue|hubbub"),
    ("bell", r"church bell|^bell$|campanology|cowbell|bicycle bell|jingle bell|tubular bells|wind chime|^chime|singing bowl|gong"),
    ("phone", r"telephone|ringtone|dial tone|busy signal"),
    ("music", r"music|guitar|piano|drum|bass$|violin|cello|flute|organ|synthes|percussion|cymbal|hi[- ]hat|instrument|harp|marimba|xylophone|glocken|vibraphone|"
     r"trumpet|trombone|saxophone|clarinet|oboe|bassoon|french horn|orchestra|banjo|mandolin|ukulele|sitar|accordion|harmonica|bagpipes|tambourine|timpani|"
     r"steelpan|theremin|zither|tabla|didgeridoo|scratching|strum|shofar|tuning fork|rimshot|maraca|jazz|rock|blues|techno|house|dubstep|reggae|funk|disco|punk|"
     r"grunge|soul|country|swing|bluegrass|opera|song|electronica|trance|flamenco|salsa|ska|lullaby|jingle|soundtrack|heavy metal|rhythm|orchestr|hip hop|ambient"),
    ("dog", r"dog|^bark|bow-wow|^yip|canidae|^howl|growl"),
    ("cat", r"^cat|meow|purr|caterwaul|^hiss"),
    ("insect", r"cricket|insect|\bbee|mosquito|\bfly|buzz$"),
    ("farm bird", r"chicken|rooster|fowl|cluck|crowing|turkey|gobble|duck|quack|goose|honk$"),
    ("bird", r"bird|crow|^caw|owl|pigeon|^coo|squawk|chirp$|flapping wings"),
    ("farm animal", r"cow|moo|cattle|pig|oink|sheep|bleat|goat|horse|neigh|clip-clop|elk"),
    ("wild animal", r"lion|coyote|whale|snake|hiss$|rattle$|mouse|rodents"),
    ("frog", r"frog|croak"),
    ("baby", r"baby|crying|whimper|wail"),
    ("laugh", r"laugh|giggl|chuckle|snicker"),
    ("crowd", r"clapping|applause|cheer|crowd|booing|battle cry|finger snapping"),
    ("breath", r"breath|snor|sigh|gasp|pant|wheeze|snort|sniff|nose blowing"),
    ("throat", r"cough|sneeze|hiccup|burp|throat|gargl|scream|slurp|chew|biting"),
    ("water", r"water|liquid|rain|ocean|waves|stream|drip|pour|splash|sink|bathtub|toilet|gurgl|trickle|gush|boiling|surf|sloshing|squish"),
    ("storm", r"thunder|^wind|rustling|whoosh"),
    ("bang", r"gun|artillery|firework|firecracker|boom|explosion|eruption|burst|machine gun|cap gun"),
    ("fire", r"^fire$|crackle|frying|sizzle"),
    ("siren", r"siren|emergency|ambulance|police|fire engine|alarm|smoke detector|buzzer|beep|foghorn"),
    ("horn", r"horn|toot|honking"),
    ("train", r"train|rail|subway|metro"),
    ("aircraft", r"air ?craft|airplane|helicopter|jet engine|propeller"),
    ("engine", r"engine|idling|truck|bus$|car|motor|traffic|race|skidding|boat|ship|accelerat|lawn mower|chainsaw|power tool|drill|vacuum|fan$|air conditioner|hair dryer|"
     r"blender|shaver|trimmer|washing|microwave|sewing|saw|printer|skateboard|bicycle"),
    ("typing", r"typ|keyboard|writing"),
    ("clock", r"clock|tick"),
    ("door", r"door|knock|drawer|cupboard|slam|creak|squeak"),
    ("steps", r"walk|run$|running|footstep|shuffling|shuffle"),
    ("break", r"break|shatter|smash|crack|crush|tearing"),
    ("clink", r"clink|chink|coin|keys|dishes|cutlery|silverware|cutting|chopping|scissors|ding$|jangling"),
    ("tap", r"tap$|thump|thud|slap|smack|click|bounc|hammer|impact|basketball|bowling|camera"),
]
KNOWN = {}


def family(name):
    if name not in KNOWN:
        KNOWN[name] = next((title for title, rule in FAMILIES if re.search(rule, name)), name)
    return KNOWN[name]


HELP = """Nothing on this computer can name sounds yet, so I can only describe them. Either of these works:

  a Mac               xcode-select --install
  any computer        pip install onnxruntime, then set LISTEN_BACK_SOUNDS to a folder with
                      yamnet.onnx and yamnet_class_map.csv from https://huggingface.co/audiomagic/yamnet-onnx"""


def engine():
    folder = os.environ.get("LISTEN_BACK_SOUNDS")
    if folder:
        return "YAMNet"
    if platform.system() == "Darwin" and shutil.which("swiftc"):
        return "the Mac's own sound recognition"
    return None


def from_mac(sounds):
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for i, sound in enumerate(sounds):
            path = Path(folder) / f"{i}.wav"
            audio.save(path, np.r_[np.zeros(audio.RATE), sound, np.zeros(audio.RATE)])
            paths.append(str(path))
        run = subprocess.run([str(hearing.mac_program("apple_sounds.swift")), str(WINDOW), *paths], capture_output=True, text=True)
    if run.returncode:
        audio.stop("The Mac sound helper failed.\n" + run.stderr[-800:])
    results = []
    for line in run.stdout.splitlines():
        rows = [(w["start"] - 1, w["end"] - 1, {k.replace("_", " "): v for k, v in w["names"].items()}) for w in json.loads(line)]
        results.append(rows)
    return results


def from_yamnet(sounds):
    try:
        import onnxruntime
    except ImportError:
        audio.stop("LISTEN_BACK_SOUNDS is set, but onnxruntime is missing. Run: pip install onnxruntime")
    folder = Path(os.environ["LISTEN_BACK_SOUNDS"])
    model = onnxruntime.InferenceSession(str(folder / "yamnet.onnx"), providers=["CPUExecutionProvider"])
    with open(folder / "yamnet_class_map.csv", newline="", encoding="utf-8") as file:
        names = [row["display_name"].split(",")[0].lower() for row in csv.DictReader(file)]
    results = []
    for sound in sounds:
        rows = []
        for shift in (0.0, 0.24):
            pad = int((1 + shift) * audio.RATE)
            data = np.r_[np.zeros(pad), sound, np.zeros(audio.RATE * 2)].astype(np.float32)
            scores = model.run(None, {model.get_inputs()[0].name: data})[0]
            for i, row in enumerate(scores):
                start = i * 0.48 - 1 - shift
                rows.append((start, start + 0.96, {names[k]: round(float(row[k]), 3) for k in np.flatnonzero(row >= 0.05)}))
        results.append(sorted(rows, key=lambda r: r[0]))
    return results


def name_all(sounds):
    kind = engine()
    if kind is None:
        return [[] for _ in sounds], None
    return (from_yamnet if kind == "YAMNet" else from_mac)(sounds), kind
