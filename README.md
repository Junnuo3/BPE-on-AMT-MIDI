# More Music per Token: Byte-Pair Encoding for Fast, Long-Form Text-to-MIDI

Junnuo Wang<sup>1</sup>, Shih-Lun Wu<sup>2</sup>

<sup>1</sup>New York University &nbsp; <sup>2</sup>Massachusetts Institute of Technology

[Blog post](https://junnuo3.github.io/BPE-on-AMT-MIDI/blog/) · [Live demo](https://jw6641--bpeyarn-live-web.us-east.modal.run/) · [Audio samples](https://junnuo3.github.io/BPE-on-AMT-MIDI/) · [Model](https://huggingface.co/Junnuo/BPE-on-AMT-MIDI)

This repository studies byte-pair encoding (BPE) over note-level MIDI tokens for
text-to-MIDI generation with a small language model. Each note is written as five
tokens taken from the compound note format of the Anticipatory Music Transformer
(AMT): onset, duration, pitch, instrument and velocity. BPE merges frequent
within-note combinations of these tokens into single tokens. We train the same
model with and without BPE, using a two-stage recipe adapted from MIDI-LLM, and
compare the generated music.

**Question.** Can reducing the number of tokens per MIDI note through BPE improve the
quality of caption-conditioned MIDI generation?

## Representation

| Field | Values | Tokens |
|---|---|---|
| Onset | 10 ms steps within a 100 s chunk | 10,000 |
| Duration | 10 ms steps, clipped to 10 s | 1,000 |
| Pitch | MIDI pitch | 128 |
| Instrument | 128 GM programs + drums | 129 |
| Velocity | 32 bins | 32 |

Songs longer than 100 s are split into non-overlapping 100 s chunks whose onsets
restart at 0. Each of the 11,289 field tokens is mapped to one Unicode
private-use character, and a note is serialized as one five-character word. BPE
learns merges only inside a word, so no token spans
two notes.

- **No BPE:** 0 merges; 5 tokens per note.
- **BPE:** 16,384 merges, learned on a random sample of 100,000 chunks drawn from
LMD-full and GigaMIDI. The merge count was chosen so that the BPE vocabulary
(27,677 tokens; 55,354 with control tokens) roughly matches AMT's vocabulary
(27,513; 55,028), which MIDI-LLM adds to its base model.

Most merged tokens combine the non-onset fields. Of the 16,384 merged tokens,
7,534 cover duration, pitch, instrument and velocity; 5,386 cover duration and
pitch; and 2,200 cover instrument and velocity. Only 111 contain an onset, so a
typical BPE note is `[onset][duration-pitch-instrument-velocity]`.

Measured on the 896 test songs:

| | Tokens per note | Music covered by one 2,048-token window (median) | Chunks that fit in one window | MIDI tokens inside the first window |
|---|---|---|---|---|
| No BPE | 5.00 | 21.4 s | 12.5% | 22.7% |
| BPE | 2.87 | 34.3 s | 21.3% | 37.7% |

## Relation to MIDI-LLM

- **MIDI-LLM** (Wu, Kim and Huang, 2025; [slSeanWU/MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM)).
We follow its recipe:
  - extend a pretrained text language model with MIDI tokens;
  - stage 1: continued pretraining on MusicPile text and GigaMIDI;
  - stage 2: caption-to-MIDI training on MidiCaps captions paired with Lakh MIDI;
  - re-caption augmented excerpts with Qwen2.5-Omni.

## Data

| Stage | Source                       |
| ----- | ---------------------------- |
| 1     | MusicPile (text)             |
| 1     | GigaMIDI (MIDI)              |
| 2     | MidiCaps captions + LMD-full |

The stage-2 split by md5:

| Split | Rule | Files |
|---|---|---|
| Train | Everything not below | 147,198 |
| Validation | md5 starts with `e` | 10,693 |
| Test | MIDI-LLM's published list (all `f`) | 896 |

## Training

Both tokenizers use identical settings:

| Setting       | Value                                                                        |
| ------------- | ---------------------------------------------------------------------------- |
| Model         | SmolLM2-135M, 2,048-token windows                                            |
| Batch         | 2 GPUs × 4 sequences × 31 accumulation steps = 507,904 tokens per step       |
| Optimizer     | AdamW, weight decay 0.1, constant learning rate after 200 warmup steps, bf16 |
| Learning rate | 3e-3 (stage 1); 1e-3 (stage 2)                                               |
| Captions      | Truncated to 256 tokens                                                      |

## Evaluation

- **FAD:** Fréchet distance between VGGish embeddings of generated and real audio.
- **CLAP:** cosine similarity between the caption and the audio, using the
LAION-CLAP music checkpoint. 
- **Chroma JS:** Jensen–Shannon distance between the histograms of 5 s-window
pitch-class entropy of generated and real pieces.
- **Groove-bar JS:** Jensen–Shannon distance between histograms of per-piece
groove similarity. Bars come from Beat This! downbeat tracking on the rendered
audio, with 64 positions per bar.

## Results

On the test split, as mean ± standard deviation over three sampling seeds (FAD and chroma JS
weight every song equally):

| Model | FAD ↓ | CLAP ↑ | Chroma JS ↓ | Groove-bar JS ↓ |
|---|---|---|---|---|
| No BPE | 0.203 ± 0.012 | 0.296 ± 0.002 | 0.145 ± 0.019 | 0.231 ± 0.011 |
| BPE | **0.191 ± 0.012** | **0.302 ± 0.003** | **0.102 ± 0.004** | **0.202 ± 0.019** |

## Long context: BPE + YaRN

The BPE model is extended from 2,048 to 32,768 tokens with YaRN and fine-tuned on whole
songs (`bpe_yarn` on Hugging Face; `python generate.py --variant bpe_yarn --prompt "..."`).

| Setting | Value |
|---|---|
| Init | BPE stage 2 |
| Context | 32,768 tokens; YaRN factor 16 over the original 2,048 |
| Data | Whole songs with captions, cropped to 32,768 tokens, with a segment marker at each 100 s chunk boundary; half use anticipation; 1 in 4 microbatches from the short excerpts |
| Steps | 20,000 at learning rate 3e-4 |

Whole pieces, on the test split (three seeds):

| Model | Context | Music per training sequence | Median generated duration | FAD ↓ | CLAP ↑ | Chroma JS ↓ | Groove-bar JS ↓ |
|---|---|---|---|---|---|---|---|
| BPE | 2K | 34 s | 21 s | **0.191 ± 0.012** | **0.302 ± 0.003** | **0.102 ± 0.004** | 0.202 ± 0.019 |
| BPE + YaRN | 32K | **191 s** | **119 s** | 0.334 ± 0.012 | 0.278 ± 0.002 | 0.241 ± 0.006 | **0.175 ± 0.021** |

The real test songs have a median length of 195 s. Music per training sequence is the median amount of
music in one training sequence, measured on the test songs.

30 s crops from the start, middle and end of long-form generations, each compared with the
same crop of the real songs. The baselines generate with a sliding window (about 50% overlap)
to the length of the real song; BPE + YaRN generates within its native 32K context.

| Crop | Model | FAD ↓ | CLAP ↑ | Chroma JS ↓ | Groove-bar JS ↓ |
|---|---|---|---|---|---|
| Start | No BPE | 0.184 | 0.275 | 0.241 | 0.407 |
| | BPE | 0.183 | **0.284** | 0.119 | 0.351 |
| | MIDI-LLM | 0.140 | 0.270 | 0.113 | 0.237 |
| | BPE + YaRN | **0.055** | 0.260 | **0.102** | **0.138** |
| Middle | No BPE | 0.630 | 0.215 | 0.372 | 0.510 |
| | BPE | 0.927 | 0.237 | **0.229** | 0.346 |
| | MIDI-LLM | 0.444 | 0.227 | 0.247 | 0.397 |
| | BPE + YaRN | **0.230** | **0.240** | 0.249 | **0.176** |
| End | No BPE | 0.675 | 0.194 | 0.386 | 0.507 |
| | BPE | 1.007 | **0.214** | **0.242** | 0.346 |
| | MIDI-LLM | 0.752 | 0.198 | 0.307 | 0.421 |
| | BPE + YaRN | **0.521** | 0.203 | 0.315 | **0.192** |

## References

- Thickstun, Hall, Donahue, Liang. *Anticipatory Music Transformer.* TMLR, 2024.
- Wu, Kim, Huang. *MIDI-LLM: Adapting Large Language Models for Text-to-MIDI Music Generation.* arXiv:2511.03942, 2025.
- Peng, Quesnelle, Fan, Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR, 2024.
- Melechovsky, Roy, Herremans. *MidiCaps: A Large-scale MIDI Dataset with Text Captions.* ISMIR, 2024.
- Raffel. *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching* (Lakh MIDI Dataset). PhD thesis, 2016.
- Lee et al. *GigaMIDI Dataset with Features for Expressive Music Performance Detection.* TISMIR, 2025.
- Yuan et al. *ChatMusician: Understanding and Generating Music Intrinsically with LLM* (MusicPile). Findings of ACL, 2024.
- Allal et al. *SmolLM2: When Smol Goes Big.* 2025.
- Kilgour et al. *Fréchet Audio Distance.* Interspeech, 2019.
- Wu et al. *Large-Scale Contrastive Language-Audio Pretraining* (LAION-CLAP). ICASSP, 2023.
- Foscarin, Schlüter, Widmer. *Beat This! Accurate Beat Tracking Without DBN Postprocessing.* ISMIR, 2024.
- Wu, Yang. *The Jazz Transformer on the Front Line* (pitch-class entropy, grooving similarity). ISMIR, 2020.

## License

Code: MIT (see `LICENSE`). The released checkpoints were trained on Lakh MIDI,
MidiCaps, GigaMIDI and MusicPile; their use is subject to those datasets' terms.
