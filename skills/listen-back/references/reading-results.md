# Reading the results

Limits for checking a voice are at the top of `scripts/checks.py` and `scripts/mix.py`. How sounds and music are described is in `scripts/shape.py` and `scripts/music.py`.

## Sounds

Naming comes from a sound recogniser: the one built into macOS, which knows 303 sounds, or YAMNet, which knows 521. It listens in windows of one or two seconds, then the start is moved to where the sound begins in the recording. Names in brackets scored nearly as high.

| It says | How it is measured |
|---|---|
| holds one note | The pitch stays within about a semitone. A semitone is one step on a piano, including the black keys. |
| notes | The pitch sits still on one note after another for at least 0.07 s each. |
| slides up, down | The pitch keeps moving. A turn counts once it goes back by 2 semitones or a third of the whole range. |
| no clear note | Less than a quarter of the sound has a steady pitch, like a clap, rain or a whoosh. |
| several notes at once | More than one note is ringing, so there is no single line to follow. |
| evenly spaced | Gaps between hits are within a tenth of each other. |
| starts suddenly, comes in quickly, builds | It gets near full volume in under 0.06 s, under 0.25 s, or longer. |
| deep, warm, even, bright, sharp and hissy | Where most of the energy sits, from below 600 Hz to above 3600 Hz. |
| clear, slightly rough, rough, noisy | How closely the wave repeats itself. |

Notes are written as a letter and an octave. A4 is 440 Hz and C4 is middle C.

## Music

- **Tempo** comes from how the hits repeat. Counting at half or double speed is the usual mistake, so those are listed too.
- **Key** compares how much each of the 12 notes is used with what is usual for each key, and leans toward the first chord. A major key and its relative minor use the same notes, so they get mixed up.
- **Chords** are major and minor only. A seventh or a suspended chord is written as the nearest of those.
- **Changes** are where the volume, bass or high end moves by a clear step and stays there.
- When a voice is on top, tempo and stops still hold up well. Key and chords are less certain.

## Words in a voiceover

The recording is turned into words, then lined up with the script. Spelling is ignored when the sound is the same, so "Claude" heard as "clawed" is listed as something to listen to, not as a mistake. Numbers match whether they are written as digits or words.

A name the listener does not know can come back as a different word even when it was said well. Treat a flagged name as a question for the user, not as proof.

## Pauses

| Limit | Where it comes from |
|---|---|
| 0.18 s inside a word | Sounds like p, t and k close the mouth for a moment, up to about 0.18 s. Longer than that is a break. |
| 0.12 s inside a phrase passed with `--together` | You asked for it in one go, so the limit is tighter. |
| 0.35 s where the script has no punctuation | Pauses of 0.2 to 1 s are normal in reading (Campione and Véronis, 2002), but they fall at the edges of phrases. |
| 1 s anywhere | The point where that study starts calling a pause long. |

Speech recognition is loose about where a pause sits, and is often wrong by a word. When a pause has no punctuation to explain it, the sound before it and after it are each listened to again on their own. If the word is whole on one side, the pause was between words. If a piece of the word is left over beside the pause, the word was broken. Short breaks that stay unclear are listed for you to listen to.

## Tone

Tone is measured in semitones, the steps between neighbouring piano keys. In the test voices, words next to each other were at most about 6 apart when nothing was wrong. A jump is reported from 7, or higher for a voice that moves around a lot. A fall at the end of a sentence is normal and is not reported.

Tone cannot be measured on very short words or whispering, so those are skipped.

## Volume and cut-offs

- A quiet word is 14 dB or more below the usual word.
- The end is reported as cut off when the last 0.02 s is still loud, less than 25 dB below the loudest speech. A clean recording fades below that.
- Clipping means the wave is flat at the top in five or more places.

## Voice over music

`mix` lines the voice up with the finished file and works out how far the voice sits above everything else during each word.

| Voice above the rest | Meaning |
|---|---|
| under 4 dB | Hard to follow. Broadcast delivery rules have used 4 as the lowest allowed. |
| 4 to 10 dB | Can be followed, but listeners in studies of voice over music ask for more. |
| 10 dB or more | Comfortable for most people. |

## What it does not measure

Whether a song is good, sad or exciting. Whether a voice sounds human, warm, bored or right for the video. Whether a name is said the way its owner says it. Accents. More than one person talking at once.
