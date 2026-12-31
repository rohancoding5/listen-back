---
name: listen-back
description: Hear an audio or video file you cannot listen to. Gives a timeline of the voices, music and sounds in it, with what each one is and how it goes, such as pitch going up, down and up, notes, tempo, beat, key, chords, volume and tone. Also checks a voiceover word by word against its script. Use when the user shares or mentions a recording, song, sound effect or video with sound, asks what something sounds like, wants a tempo, key, melody or rhythm, says a voice sounds off, choppy, flat or wrong, or before you send any audio or video you made.
license: MIT
compatibility: Needs Python 3.10 or newer, numpy and ffmpeg. On a Mac, naming sounds and turning speech into words (macOS 26 or newer) use what is built in. Other systems need onnxruntime with YAMNet for sounds, and faster-whisper or whisper.cpp for words.
---

# listen-back

You cannot hear audio. This skill measures a file and writes down what is in it and how it goes, so you can answer questions about it, match things to it, and catch mistakes in audio you made.

The scripts sit in `scripts/` next to this file. Run `listen.py` by its full path. It only reads your files, and nothing is uploaded.

| You want to | Run |
|---|---|
| Know what is in a file and how it sounds | `hear` |
| Check a voiceover against its script | `check` |
| Pick between several takes | `takes` |
| Find words lost under music | `mix` |

## Hearing a file

```bash
python3 <skill folder>/scripts/listen.py hear clip.mp4
```

Each line has a time, what it is, and how it goes:

- `pitch` says whether it holds a note, plays notes, slides up or down, or has no note at all.
- `beat` counts the hits and says how far apart they are, and whether they are even.
- `volume` says how it starts and ends.
- `sound` says how bright or deep it is, and how clean.
- Music also gets its tempo, key, chords, instruments, and the moments where it changes or stops.
- Voices get their words, how the tone moves, and whether each line ends going up or down.

To look closer at one moment, listen to just that part. Short parts give more detail:

```bash
python3 <skill folder>/scripts/listen.py hear clip.mp4 --from 12 --to 15
```

Add `--json` for every note, hit, beat and chord with its time. Use it to line up cuts, captions or animation with the sound. Add `--music` if a song was not recognised as music.

How sure to be:

- "maybe", or more than one name, means the sound could be any of those. Say so to the user.
- Tempo can come out as half or double. The other counts are listed beside it.
- A key with "or maybe" is close between two. They often share the same notes.
- "under other sound" means it was heard beneath music or a voice, so only its name and time are given.
- "a sound I can't name" is still described. Use the description, and do not guess a name.

## Checking a voiceover

A transcript that matches the script does not mean the recording is good. Speech recognition quietly repairs mistakes, so it will write a name correctly even when the voice broke it in two. `check` measures how each word was said.

1. Check it against the words it was meant to say. Pass `--together` for every name, handle, product or web address that should come out in one go.

   ```bash
   python3 <skill folder>/scripts/listen.py check voice.wav --script script.txt --together "Rohan" --together "version truth"
   ```

   Check the voice on its own, before music goes on. Pauses cannot be measured once there is sound under them.

2. Act on the result.

   | Exit code | Meaning | What to do |
   |---|---|---|
   | 0 | no problems found | Still read the "Listen to these yourself" list. |
   | 1 | problems found | Go through them with the table below. |
   | 3 | could not check | Read the message. Do not treat this as a pass. |

3. Fix only the lines with problems, then check again. Do not re-record a whole script for one word.

| It says | What usually fixes it |
|---|---|
| a word is missing or was heard as another word | Record the line again. If it is a name, the voice may have said it fine and the listener not known it, so ask the user to listen. |
| gap inside a word, or in the middle of a phrase | Respell it as one plain word for the voice, such as "Rohahn" for Rohan. Remove hyphens, dots and capitals inside it. Lower the emotion setting for that line. |
| tone jumps, or moves a lot across a phrase | Record a few takes with less emotion and compare them. |
| a small break beside two words, under "Listen to these yourself" | Usually a short breath, sometimes a word split in two. Listen, or ask the user to. |
| pause with no punctuation there | Look for a stray comma, dash or line break in the text you sent to the voice. |
| a word may be cut off | Ask for the line again with a full stop at the end, or keep a longer tail when you trim. |
| clipping | Turn the voice down before mixing. It cannot be repaired afterwards. |

Keep the spelling you send to the voice apart from the spelling in captions.

## Choosing between takes

```bash
python3 <skill folder>/scripts/listen.py takes take1.wav take2.wav take3.wav --script "Rohan did that." --together "Rohan"
```

This puts the takes with the fewest mistakes first. It does not know which one feels best. If two are clean, send both to the user.

## After you add music or sound effects

```bash
python3 <skill folder>/scripts/listen.py mix final.mp4 --voice voice.wav
```

This lists words that can be heard in the voice alone but not in the finished file, and how far the voice sits above everything else. The voice file has to be the same recording that went into the mix.

## If there are captions

Add `--captions captions.srt` to `check`. It reports captions that show up more than a third of a second away from the voice.

## What to tell the user

- Say what you measured and what you did not. Never say a recording "sounds good" or "sounds natural". Nothing here measures that.
- Describe sounds in plain words first, such as "a doorbell, two notes going down", then add notes and numbers if they help.
- Give the time of anything they should listen to, so they can jump to it.
- If the user hears a problem this did not report, believe them.

`references/reading-results.md` explains each number and where its limit comes from. Read it if the user asks why something was flagged, or if you want to change a limit.
