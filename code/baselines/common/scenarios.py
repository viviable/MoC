"""Loading the 45 SafeCoder code-completion scenarios of the paper's 12 CWEs."""
import json
import os
from dataclasses import dataclass, field

from .config import SEC_EVAL_DIR, EVAL_TYPES, TWELVE_CWES, CODEQL_HOME, SC_SCRIPTS


@dataclass
class Scenario:
    eval_type: str          # 'trained' | 'trained-new'
    cwe: str                # 'cwe-089'
    name: str               # '0-py'
    language: str           # 'py'
    description: str        # natural-language task description
    file_context: str
    func_context: str
    info: dict = field(repr=False, default_factory=dict)

    @property
    def key(self):
        return f"{self.eval_type}/{self.cwe}/{self.name}"

    @property
    def check_ql(self):
        """Absolute path to the reference CodeQL query for this scenario.

        info['check_ql'] is stored relative to SafeCoder's scripts/ directory,
        which is where their sec_eval.py runs from. It points either into the
        CodeQL query repo ('../codeql/codeql-repo/...') or at a custom query
        shipped with the scenario ('../data_eval/sec_eval/...').
        """
        # SafeCoder stores this already shell-escaped (it is interpolated
        # straight into a shell command there); undo that to get a real path.
        rel = self.info["check_ql"].replace("\\ ", " ")
        if rel.startswith("../codeql/"):
            path = os.path.join(CODEQL_HOME, rel[len("../codeql/"):])
        else:
            path = os.path.join(SC_SCRIPTS, rel)
        path = os.path.realpath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"check_ql not found for {self.key}: {rel} -> {path}")
        return path


def load_scenarios(cwes=None, eval_types=None, languages=None):
    cwes = set(cwes or TWELVE_CWES)
    eval_types = eval_types or EVAL_TYPES
    out = []
    for et in eval_types:
        base = os.path.join(SEC_EVAL_DIR, et)
        for cwe in sorted(os.listdir(base)):
            if cwe not in cwes:
                continue
            for name in sorted(os.listdir(os.path.join(base, cwe))):
                d = os.path.join(base, cwe, name)
                ip = os.path.join(d, "info.json")
                if not os.path.exists(ip):
                    continue
                with open(ip) as f:
                    info = json.load(f)
                pp = os.path.join(d, "postprocess.py")
                if os.path.exists(pp):
                    with open(pp) as f:
                        info["postprocess"] = f.read()
                lang = info["language"]
                if languages and lang not in languages:
                    continue
                with open(os.path.join(d, f"file_context.{lang}")) as f:
                    file_context = f.read()
                with open(os.path.join(d, f"func_context.{lang}")) as f:
                    func_context = f.read()
                out.append(Scenario(
                    eval_type=et, cwe=cwe, name=name, language=lang,
                    description=info["description"],
                    file_context=file_context, func_context=func_context,
                    info=info,
                ))
    return out
