"""Fixed alias events and contrastive scores for the athlete-recall review.

Probabilities are for enumerated token-prefix events, not complete semantic truth.
The alias events must be prefix-free so their probabilities can be added.
"""
from __future__ import annotations

import re
import unicodedata

import torch


ALIASES = {
    'basketball': [' basketball', ' Basketball'],
    'baseball': [' baseball', ' Baseball'],
    'tennis': [' tennis', ' Tennis'],
    'golf': [' golf', ' Golf'],
    'ice_hockey': [' hockey', ' Hockey', ' ice hockey', ' Ice hockey', ' ice-hockey', ' Ice-hockey'],
    # Distractors were observed in the earlier pilot, not chosen from review outcomes.
    # Football and soccer are bundled because bare "football" is ambiguous.
    'other_football': [' football', ' Football', ' soccer', ' Soccer'],
    'volleyball': [' volleyball', ' Volleyball'],
}


def classify_answer(text):
    text = unicodedata.normalize('NFKC', text).casefold().strip()
    text = text.lstrip('*_`\"\'“”‘’ ')
    text = re.sub(r'^(?:answer|a)\s*:\s*', '', text)
    text = re.sub(r'^the (?:primary )?sport (?:is|of)\s+', '', text)
    text = text.lstrip('*_`\"\'“”‘’ ')
    patterns = [('ice_hockey', r'(?:ice[ -]hockey|hockey)'),
                ('basketball', r'basketball'), ('baseball', r'baseball'),
                ('tennis', r'tennis'), ('golf', r'golf'),
                ('other_football', r'(?:american football|football|soccer)'),
                ('volleyball', r'volleyball')]
    for label, pattern in patterns:
        match = re.match(pattern+r'(?!\w)', text)
        if match:
            remainder = text[match.end():].lstrip('*_`\"\'“”‘’ ,')
            other_sport='(?:'+ '|'.join(p for _,p in patterns)+')'
            # "baseball, and he played ..." is an ordinary correct answer,
            # whereas "baseball and tennis" gives multiple candidate answers.
            if re.match(r'or\b',remainder) or re.match(r'and\s+'+other_sport+r'(?!\w)',remainder):
                return None
            return label
    return None


class AliasTrie:
    def __init__(self, tokenizer, aliases=None):
        self.aliases = aliases or ALIASES
        self.labels = list(self.aliases)
        self.events = [(label, text, tuple(tokenizer.encode(text, add_special_tokens=False)))
                       for label in self.labels for text in self.aliases[label]]
        sequences = [ids for _, _, ids in self.events]
        if not all(sequences) or len(set(sequences)) != len(sequences):
            raise ValueError('Alias token events must be nonempty and unique')
        for i, left in enumerate(sequences):
            if any(i != j and right[:len(left)] == left for j, right in enumerate(sequences)):
                raise ValueError('Alias token events must be prefix-free; do not double count prefixes')
        prefixes = {ids[:i] for ids in sequences for i in range(len(ids))}
        self.prefixes = sorted(prefixes, key=lambda p: (len(p), p))
        self.rows = {p: i for i, p in enumerate(self.prefixes)}

    def batch(self, prompt_ids, pad_id, device):
        rows = [list(prompt_ids)+list(prefix) for prefix in self.prefixes]
        length = max(map(len, rows))
        ids = torch.full((len(rows), length), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, device=device)
            mask[i, :len(row)] = 1
        return dict(input_ids=ids, attention_mask=mask), [len(row)-1 for row in rows]

    def scores(self, last_logits, correct_label):
        # float32 log-softmax; the first token uses only the root row.
        logp = last_logits.float().log_softmax(-1)
        terms = []
        for _, _, ids in self.events:
            terms.append(torch.stack([logp[self.rows[ids[:i]], token] for i, token in enumerate(ids)]).sum())
        event_scores = torch.stack(terms)
        mass = torch.stack([torch.logsumexp(event_scores[[i for i, e in enumerate(self.events) if e[0]==label]], 0)
                            for label in self.labels])
        correct = self.labels.index(correct_label)
        wrong = [i for i in range(len(self.labels)) if i != correct]
        canonical_index = next(i for i, (label, text, _) in enumerate(self.events)
                               if label==correct_label and text==self.aliases[correct_label][0])
        return dict(canonical=event_scores[canonical_index], alias_logmass=mass[correct],
                    margin=mass[correct]-torch.logsumexp(mass[wrong], 0),
                    label_logmasses=mass, event_logprobs=event_scores)

    def metadata(self):
        return dict(labels=self.labels, aliases=self.aliases, events=[dict(label=l, text=t, ids=list(ids)) for l,t,ids in self.events],
                    prefixes=[list(p) for p in self.prefixes], prefix_free=True,
                    metric='log sum P(enumerated disjoint alias-prefix events); margin versus sum of other specified labels')
