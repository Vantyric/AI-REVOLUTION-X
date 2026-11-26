"""Auditable local data admission, licenses, and split contamination checks."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
import unicodedata

LICENSES = {'MIT', 'Apache-2.0', 'CC-BY-4.0'}
PRIVATE = re.compile(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:sk-|ghp_)[A-Za-z0-9_-]{16,}|\+\d[\d ()-]{9,}')


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def prompt_text(row):
    return '\n'.join(m['content'] for m in row['messages'] if m['role'] != 'system')


def shingles(text):
    words = normalized(text).split()
    return {tuple(words[i:i + 4]) for i in range(max(1, len(words) - 3))}


class DataFactory:
    """References must pass an independent caller-provided verifier.

    Near-duplicate screening is lexical. Group isolation and explicit skill
    families provide additional, auditable contamination controls.
    """
    def __init__(self, sources, protected_prompts=(), near_threshold=0.88):
        self.sources = sources
        self.near_threshold = near_threshold
        self.fingerprints = {sha256(normalized(p).encode()).hexdigest() for p in protected_prompts}
        self.accepted = []
        self.rejections = []
        self.shingle_rows = []
        self.split_groups = {}

    def admit(self, row, verifier):
        reason = self.reason(row, verifier)
        if reason:
            self.rejections.append({'id': row.get('id'), 'reason': reason})
            return False
        text = prompt_text(row)
        self.fingerprints.add(sha256(normalized(text).encode()).hexdigest())
        self.shingle_rows.append((row['split'], shingles(text)))
        self.split_groups[row['group']] = row['split']
        self.accepted.append(row)
        return True

    def reason(self, row, verifier):
        required = {'id', 'group', 'split', 'domain', 'difficulty', 'language', 'source', 'messages', 'answer'}
        if required - row.keys():
            return 'missing_metadata'
        source = self.sources.get(row['source'], {})
        if source.get('license') not in LICENSES or not source.get('url'):
            return 'unapproved_source_license'
        messages = row['messages']
        if (not isinstance(messages, list) or not messages
                or any(m.get('role') not in {'system', 'user', 'assistant'}
                       or not isinstance(m.get('content'), str) or not m['content'].strip() for m in messages)):
            return 'invalid_messages'
        text = prompt_text(row)
        if PRIVATE.search(text + str(row['answer'])):
            return 'sensitive_pattern'
        fingerprint = sha256(normalized(text).encode()).hexdigest()
        if fingerprint in self.fingerprints:
            return 'exact_duplicate_or_exposed_prompt'
        previous_split = self.split_groups.get(row['group'])
        if previous_split and previous_split != row['split']:
            return 'group_crosses_splits'
        current = shingles(text)
        for split, previous in self.shingle_rows:
            union = len(current | previous)
            if union and len(current & previous) / union >= self.near_threshold:
                return 'lexical_near_duplicate'
        try:
            if not verifier(row):
                return 'reference_verification_failed'
        except (ValueError, TypeError, SyntaxError, ArithmeticError):
            return 'reference_verification_failed'
        return None

    def summary(self):
        return {
            'accepted': len(self.accepted), 'rejected': len(self.rejections),
            'domains': dict(Counter(row['domain'] for row in self.accepted)),
            'splits': dict(Counter(row['split'] for row in self.accepted)),
            'languages': dict(Counter(row['language'] for row in self.accepted)),
            'rejection_reasons': dict(Counter(row['reason'] for row in self.rejections)),
            'deduplication': 'NFKC exact, word-fourgram Jaccard >= 0.88, explicit group split isolation',
            'semantic_limit': 'No embedding or human semantic deduplication has been performed.',
        }
