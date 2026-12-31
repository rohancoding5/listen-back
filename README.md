# listen-back

A skill that lets AI agents hear a sound file: the words, the music and the sounds, and how each one goes.

This is what it says about a clip with a question, a doorbell and then some music:

```
clip.wav, 27.7 s, heard with the Mac's own sound recognition and the Mac's own speech recognition

0:00.5 to 0:02.0  voice: Wait, did you hear that?
    voice       tone goes down, up, ends going up, like a question
0:02.9 to 0:04.8  door bell (or door)
    pitch       notes F#5 D5, going down
    volume      starts suddenly, fades over 1.0 s
    sound       warm, clear
0:04.8 to 0:27.1  music
    beat        96 beats a minute, steady, could also be counted as 48 or 192
    key         A minor
    chords      Am F Am F C G Am F
    sounds like synthesizer, piano, electric piano, glockenspiel
    0:11.3      gets louder, the high end comes in, such as cymbals or hats
```

It works with any agent that reads the open [Agent Skills](https://agentskills.io) format, including Claude Code, Codex, Cursor, GitHub Copilot, Gemini CLI, OpenCode and Windsurf. Everything runs on your own computer. There is no account, no API key and nothing is uploaded.

## Why this exists

Most coding agents can look at a picture but can't hear anything. Give one a video and it works from the frames. Give it a song and it guesses.

I found this out when an agent made me a voiceover. Every word was correct. Then I played it, and the voice said my name in pieces with a pause between them, and read my username in a few different tones.

There are already good tools that cover part of this. Some write down the words, some find the tempo and key of a song, and [say-it-right](https://github.com/logitsolutionsai/say-it-right) goes deep on whether names are pronounced correctly. I couldn't find one that puts voices, music and everyday sounds on the same timeline and says how each one goes: up, down, two notes, eight even taps, fades out slowly. So I made this.

I left out pictures of the sound on purpose. In [one test](https://arxiv.org/abs/2612.15377) the best AI models could read about one word in ten from them. Plain words and numbers work better.

## Install

With the [skills](https://github.com/vercel-labs/skills) installer, which finds the agents you use:

```bash
npx skills add rohancoding5/listen-back
```

Or copy the folder yourself:

```bash
git clone https://github.com/rohancoding5/listen-back.git
cp -r listen-back/skills/listen-back <skills folder>/
```

| Agent | Skills folder in a project |
|---|---|
| Claude Code | `.claude/skills` |
| Codex, Cursor, GitHub Copilot, Gemini CLI, OpenCode, Windsurf and most others | `.agents/skills` |

For Claude Code you can also use `~/.claude/skills` to have it in every project.

You need Python 3.10 or newer, `numpy` and `ffmpeg`. That is enough for pitch, beat, volume, tempo, key and chords. Naming sounds and writing down words need a little more:

| | On a Mac | Anything else |
|---|---|---|
| Naming sounds | Built in. Needs Xcode or its command line tools. | `pip install onnxruntime`, then put `yamnet.onnx` and `yamnet_class_map.csv` from [this page](https://huggingface.co/audiomagic/yamnet-onnx) (16 MB) in a folder and set `LISTEN_BACK_SOUNDS` to it |
| Words | Built in from macOS 26. Run `python3 scripts/listen.py setup` once. | `pip install faster-whisper`, which downloads its model the first time |

If you already use whisper.cpp, set `LISTEN_BACK_MODEL` to your model file and it will use that for words.

## What the agent does with it

The instructions in `SKILL.md` tell the agent to listen before it answers a question about a sound, to say when it isn't sure, and to check any voiceover it makes for you. They also tell it to never say something "sounds good", because nothing here can measure that.

You can run it yourself too. In these examples `scripts` stands for the `scripts` folder inside the skill.

### hear

```bash
python3 scripts/listen.py hear clip.mp4
```

| For | It tells you |
|---|---|
| Any sound | what it is, whether the pitch holds, plays notes or slides up and down, how many hits and how even, how it starts and ends, how bright and how clean it is |
| Music | tempo and beats, key, chords, instruments, and where it gets louder, thins out or stops |
| Voices | the words, how the tone moves, and whether each line ends going up or down |

Use `--from 12 --to 15` to listen to one part more closely. With `--json` you get the time of every note, hit, beat and chord, which is handy for cutting a video to music.

### check

For a voiceover, against the words it was meant to say.

```bash
python3 scripts/listen.py check voice.wav --script script.txt --together "Rohan"
```

| It looks for | Example |
|---|---|
| Missing, wrong and extra words | “stars” was heard as “cars” |
| A gap inside a word | 0.35 s gap inside “Rohan” |
| A pause where the script has no punctuation | 0.55 s pause between “because” and “the” |
| Sudden jumps in tone | tone jumps up 12 semitones from “the” to “voice” |
| Names and phrases that should come out in one go | 0.20 s gap in the middle of “Rohan coding five” |
| Quiet words, cut-off endings and clipping | the sound stops suddenly at the end |
| Captions out of step, with `--captions captions.srt` | caption shows 0.60 s late |

It also gives you the pace, tone range and loudness, and a short list of words it was not sure about so you know where to listen.

### takes

```bash
python3 scripts/listen.py takes take1.wav take2.wav take3.wav --script "Rohan did that."
```

Puts the takes with the fewest mistakes first.

### mix

```bash
python3 scripts/listen.py mix final.mp4 --voice voice.wav
```

Compares the voice on its own with the finished file and lists the words that got lost.

Every command takes `--json`. `check` and `mix` exit with 0 when nothing was wrong, 1 when there are problems and 3 when they could not check.

## How well it works

I tested it on recordings where I already knew the answer. I set the limits on one set of clips, and these scores are from a different set I kept aside.

**Sounds and music**

| Test | Result |
|---|---|
| Naming 26 everyday recordings, on a Mac | 20 right first time, 22 with the right name in the list |
| The same recordings with YAMNet | 21 right first time, 22 with the right name in the list |
| Pitch sliding up and down, 40 clips | every move right in 38, or 37 with hiss added |
| Short tunes, 40 clips | right note for note in 39, with or without hiss |
| Counting hits, 40 clips | exact in all 40, or 29 with hiss added |
| Speed of those hits | within 5% in all 40 |
| Tempo of 40 songs | right in 32, half or double in the other 8 |
| Key of 40 songs | right in 35, and 2 more were the major or minor key that shares the same notes |
| Chords of those songs | all right |
| 10 clips with a voice, then a sound, then music | all voices and sounds found and named, 7 of 10 music starts within half a second, 8 extra sounds listed that were not there |

**Voiceovers**

25 clean clips from 5 computer voices, then the same clips with one mistake added to each.

| Mistake | Caught on a Mac | Caught with whisper.cpp |
|---|---|---|
| Missing word | 25 of 25 | 25 of 25 |
| Wrong word | 25 of 25 | 25 of 25 |
| Cut-off ending | 25 of 25 | 25 of 25 |
| Clipping | 25 of 25 | 25 of 25 |
| Pause in an odd place | 15 of 25 | 19 of 25 |
| Word broken in two by 0.4 s | right spot in 22 of 25, called a broken word in 14 | right spot in 20 of 25, called a broken word in 14 |
| Sudden jump in tone | 10 of 20 | 12 of 24 |
| Clean clips with nothing flagged | 21 of 25 | 23 of 25 |

With music underneath, it caught 13 of 13 words I buried, blamed 3 clear words that sat in the same clips, and passed 11 of 13 clean mixes. Its reading of how far the voice sits above the music was off by 0.4 dB on average.

Missing, wrong and cut-off words are reliable. Odd pauses and tone jumps get missed often, so still listen to anything important.

## Known limitations

- The tempo, key and note tests used music and tones I generated, so the answers were certain. Songs with a full band, loose timing or heavy effects will be harder.
- Tempo is often counted at half or double speed. The other counts are always listed.
- Chords are major and minor only.
- When sounds overlap, the quieter one may be missed, and only its name and time are given.
- It names common sounds. Something unusual gets described without a name.
- It can't tell you if a song is good, if a voice feels human, or if a name is said the way its owner says it. Play things yourself before you post them.
- The voice tests used computer voices reading English. Other languages work if your speech recognition knows them, but I haven't measured how well.
- I ran it on a Mac, including with YAMNet and whisper.cpp. I haven't tried the faster-whisper route, Windows or Linux yet.
- A word broken in two is sometimes reported as a pause beside that word.

## Development

```bash
python3 -m unittest discover -s tests
python3 tests/bench_shapes.py score
python3 tests/bench_music.py score
python3 tests/bench_sounds.py <ESC-50 folder> score
python3 tests/bench_scenes.py <ESC-50 folder> score
python3 tests/bench.py score
python3 tests/bench_mix.py score
```

The first three commands need nothing but numpy and ffmpeg. The sound tests use recordings from [ESC-50](https://github.com/karolpiczak/ESC-50), with `esc50.csv` and an `audio` folder inside the folder you pass. The last three make recordings with the voices built into macOS, so they only run on a Mac.

MIT license
