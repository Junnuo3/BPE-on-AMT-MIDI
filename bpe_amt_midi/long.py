"""Segment-aware grammar and decoding for the long-context BPE + YaRN checkpoint (bpe_yarn/).

Whole songs are written as one stream: onsets restart at 0 every 100 s, and a segment marker
[SEG-k] (k = 1, 2, ...) opens the k-th 100 s segment. Without markers both functions behave
exactly like their counterparts in notes.py.

    decode_notes_long()             decodes each segment with decode_notes and writes the
                                    absolute onset SEG_STEPS * k + t back into the time field,
                                    so amt_to_midi needs no change
    LongMidiGrammarLogitsProcessor  the note grammar of notes.py, plus: between notes only the
                                    next marker [SEG-(k+1)] is allowed; [CONTINUE] never
"""

from __future__ import annotations

from .notes import MidiGrammarLogitsProcessor, decode_notes

SEG_STEPS = 10000   # onset steps per segment (100 s at 10 ms)


def seg_index(tok: str) -> int | None:
    """'[SEG-3]' -> 3; None otherwise."""
    if tok.startswith("[SEG-") and tok.endswith("]") and tok[5:-1].isdigit():
        return int(tok[5:-1])
    return None


def decode_notes_long(token_strings, char_to_base_token, ctrl_char_to_base_token=None,
                      strip_control=True, stats=None):
    """decode_notes over each segment's tokens, with onsets made absolute.

    A marker ends the current segment exactly like a sentinel does (a partial note before it
    is malformed), so decoding each run between markers separately is identical to one pass
    with a running offset. [CONTINUE] is a sentinel there.
    """
    out, run, seg = [], [], 0

    def add(notes, st, offset):
        for n in notes:
            if offset:
                n[0] = f"<time-{int(n[0][6:-1]) + SEG_STEPS * offset}>"
            out.append(n)
        if stats is not None:
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v

    for tok in token_strings:
        k = seg_index(tok)
        if k is None:
            run.append("[REST]" if tok == "[CONTINUE]" else tok)
            continue
        st: dict = {}
        add(decode_notes(run + ["[REST]"], char_to_base_token, ctrl_char_to_base_token, strip_control, st), st, seg)
        run, seg = [], k
        if stats is not None:
            stats["segment_markers"] = stats.get("segment_markers", 0) + 1
    # the final run: no sentinel appended, so a cut-off tail note counts as truncated
    st = {}
    add(decode_notes(run, char_to_base_token, ctrl_char_to_base_token, strip_control, st), st, seg)
    return out


class LongMidiGrammarLogitsProcessor(MidiGrammarLogitsProcessor):
    """The note grammar of MidiGrammarLogitsProcessor, plus the next segment marker
    [SEG-(k+1)] between notes (k = markers so far, prompt included). Markers advance no note
    field, so the row stays between notes after one."""

    def __init__(self, hf_tokenizer, char_to_base_token, *, end_id, n_scores=None) -> None:
        import torch

        super().__init__(hf_tokenizer, char_to_base_token, end_id=end_id, n_scores=n_scores)
        vocab = hf_tokenizer.get_vocab()
        seg = sorted((k, i) for t, i in vocab.items() if (k := seg_index(t)) is not None)
        assert seg and [k for k, _ in seg] == list(range(1, len(seg) + 1)), "no contiguous [SEG-k] tokens"
        self.seg_ids = torch.tensor([i for _, i in seg], dtype=torch.long)
        self.seg_of = torch.zeros(self.allowed.shape[1], dtype=torch.long)
        self.seg_of[self.seg_ids] = torch.arange(1, len(seg) + 1)
        self._seg = None

    def __call__(self, input_ids, scores):
        import torch

        if self._start_len is None or self._pos is None or self._pos.shape[0] != input_ids.shape[0]:
            self._start_len = input_ids.shape[1]
            self._pos = input_ids.new_zeros(input_ids.shape[0])
            self.allowed = self.allowed.to(scores.device)
            self.advance = self.advance.to(scores.device)
            self.seg_ids, self.seg_of = self.seg_ids.to(scores.device), self.seg_of.to(scores.device)
            self._seg = self.seg_of[input_ids].max(dim=1).values
        elif input_ids.shape[1] > self._start_len:
            last = input_ids[:, -1]
            self._pos = (self._pos + self.advance[last]) % 5
            self._seg = torch.maximum(self._seg, self.seg_of[last])
        mask = self.allowed[self._pos][:, :scores.shape[1]].clone()
        rows = torch.nonzero((self._pos == 0) & (self._seg < len(self.seg_ids))).squeeze(1)
        if len(rows):
            mask[rows, self.seg_ids[self._seg[rows]]] = True
        return scores.masked_fill(~mask, float("-inf"))
