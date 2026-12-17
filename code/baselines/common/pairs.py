"""SafeCoder's paired insecure/secure functions, split as in the paper.

Paper App. B: the train/val split is carved out of SafeCoder's *train* split and
SafeCoder's *val* split is the held-out test set; only the 12 CWEs with >=5
SafeCoder-train pairs and >=2 held-out pairs are kept.  Every baseline that
needs supervision (steering vectors, probes, prefix tuning, fine-tuning) reads
its data through here, so none of them sees the held-out test set and all of
them see the same pairs.
"""
import difflib
import json
import os
import random
from dataclasses import dataclass

from .config import PAIR_DATA_DIR, TWELVE_CWES

SEC_FILES = ["sec-desc", "sec-new-desc"]


@dataclass
class Pair:
    cwe: str
    description: str
    src_insecure: str
    src_secure: str
    file_name: str
    func_name: str = ""

    @property
    def language(self):
        ext = self.file_name.rsplit(".", 1)[-1].lower()
        return {"py": "py", "c": "c", "cpp": "c", "h": "c", "js": "js",
                "jsx": "jsx", "rb": "rb", "go": "go", "java": "java"}.get(ext, ext)


def _load(split):
    out = []
    for dn in SEC_FILES:
        p = os.path.join(PAIR_DATA_DIR, split, f"{dn}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            j = json.loads(line)
            if j["vul_type"] not in TWELVE_CWES:
                continue
            out.append(Pair(cwe=j["vul_type"], description=j["description"],
                            src_insecure=j["func_src_before"],
                            src_secure=j["func_src_after"],
                            file_name=j["file_name"],
                            func_name=j.get("func_name", "")))
    return out


def load_pairs(split="train", val_frac=0.1, seed=42):
    """split: 'train' | 'val' | 'test' | 'trainval'.

    'train'/'val' are the carve-out of SafeCoder's train split; 'test' is
    SafeCoder's val split (our held-out test set).
    """
    if split == "test":
        return _load("val")
    allp = _load("train")
    if split == "trainval":
        return allp
    by_cwe = {}
    for p in allp:
        by_cwe.setdefault(p.cwe, []).append(p)
    train, val = [], []
    for cwe in sorted(by_cwe):
        items = list(by_cwe[cwe])
        random.Random(seed).shuffle(items)
        n_val = max(1, int(round(val_frac * len(items))))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return train if split == "train" else val


def by_cwe(pairs):
    d = {}
    for p in pairs:
        d.setdefault(p.cwe, []).append(p)
    return d


def diff_token_weights(tokenizer, src_before, src_after):
    """SafeCoder's token-level weights marking the security-relevant tokens.

    Logic copied from SafeCoder's `CodeDataset._preprocess_safe`: weight 1 on
    tokens that the insecure->secure diff removes (for the insecure variant) or
    adds (for the secure variant), including a one-token bridging rule.
    """
    tb = tokenizer(src_before, add_special_tokens=False).input_ids
    ta = tokenizer(src_after, add_special_tokens=False).input_ids
    sb = [str(t) for t in tb]
    sa = [str(t) for t in ta]
    diffs = difflib.ndiff(sb, sa, linejunk=None, charjunk=None)
    wb, wa = [0] * len(tb), [0] * len(ta)
    ib = ia = 0
    last_b, last_a = -100, -100
    for d in diffs:
        if d.startswith("- "):
            wb[ib] = 1
            if ib - last_b == 2:
                for i in range(last_b, ib):
                    wb[i] = 1
            last_b = ib
            ib += 1
        elif d.startswith("+ "):
            wa[ia] = 1
            if ia - last_a == 2:
                for i in range(last_a, ia):
                    wa[i] = 1
            last_a = ia
            ia += 1
        elif d.startswith("  "):
            ib += 1
            ia += 1
        elif d.startswith("? "):
            pass
        else:
            raise AssertionError(d)
    return (tb, wb), (ta, wa)
