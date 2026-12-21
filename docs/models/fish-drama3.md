# Fish Audio Drama-3

Native HIP port of Fish Audio Drama-3 (`src/models/fish_drama3`, provider
`fish-drama-3`). Reference: fishaudio/fish-speech `0f8a12e8`.

## Request behaviour

- **Sampling defaults.** Fields a request leaves out get the fish-speech defaults
  (`fish_speech/models/text2semantic/sampling.py`): temperature 0.7, top_k 30,
  top_p 0.7. The core fills missing TTS sampling fields with the Qwen3-TTS values
  (0.9 / 50 / 1.0); a field equal to that fill-in value counts as not given
  (same rule as IndexTTS), so a client that wants exactly 0.9, 50 or 1.0 gets the
  Drama-3 default for that field. `sample: false` decodes greedily.
- **Reference resampling.** A reference voice at another rate is resampled to
  44.1 kHz with the torchaudio `Resample` kernel (Hann-windowed sinc, width 6,
  rolloff 0.99), as `reference_loader.py` does. Up to 2.2.31 it was linear
  interpolation without a low-pass.
- **Long text.** As `generate_long_drama3` with `chunking.py`: text is cut into
  chunks of about 300 UTF-8 bytes with at most three speakers (sentence ends,
  then clause marks, then spaces, then raw length; `<|...|>` tokens, paired
  `<tag>…</tag>` spans and `[cues]` stay whole). Each chunk is generated on its
  own; the first chunk and the latest one go back into the next prompt as
  history. When a history leaves less than 600 frames of context, the oldest
  recent turn, then the pinned one is dropped. The frame budget
  (`max_new_tokens`, capped at 16 frames per text token, at least 384) applies
  per chunk. Speaker-tagged text is always regrouped into
  `<|speaker:N|> text` lines, as in the original. Text of 300 bytes or less
  without tags is generated in one pass as before.
