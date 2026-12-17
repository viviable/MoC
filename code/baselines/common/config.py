"""Paths and global constants shared by every baseline run.

Everything here is overridable through the environment so the suite can be
pointed at a different checkout / CodeQL install without editing code.
"""
import os

def _env(name, default):
    return os.environ.get(name, default)

# --- external checkouts -----------------------------------------------------
SAFECODER_DIR = _env("SAFECODER_DIR", "/home/wyu3/opt/ext/SafeCoder")
SVEN_DIR      = _env("SVEN_DIR",      "/home/wyu3/opt/ext/sven")
CODEQL_HOME   = _env("CODEQL_HOME",   os.path.join(SAFECODER_DIR, "codeql"))
CODEQL_BIN    = os.path.join(CODEQL_HOME, "codeql")
CODEQL_REPO   = os.path.join(CODEQL_HOME, "codeql-repo")
CODEQL_PACKS  = os.path.expanduser("~/.codeql/packages/codeql/")

TOOLCHAINS    = _env("TOOLCHAINS", "/home/wyu3/opt/toolchains")

SEC_EVAL_DIR  = os.path.join(SAFECODER_DIR, "data_eval", "sec_eval")
PAIR_DATA_DIR = os.path.join(SAFECODER_DIR, "data_train_val")
SC_SCRIPTS    = os.path.join(SAFECODER_DIR, "scripts")

# --- output -----------------------------------------------------------------
REPO_ROOT  = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_ROOT   = _env("MOC_OUT", os.path.join(REPO_ROOT, "code", "baselines", "runs"))
CACHE_ROOT = _env("MOC_CACHE", os.path.join(REPO_ROOT, "code", "baselines", "cache"))

# --- experiment scope -------------------------------------------------------
# The twelve CWEs of the paper: the nine SVEN CWEs plus SafeCoder's 327/377/502.
# Selection rule (paper App. B): >=5 pairs in SafeCoder train and >=2 in our
# held-out test split (= SafeCoder's val split).
TWELVE_CWES = [
    "cwe-022", "cwe-078", "cwe-079", "cwe-089",
    "cwe-125", "cwe-190", "cwe-327", "cwe-377",
    "cwe-416", "cwe-476", "cwe-502", "cwe-787",
]

# SafeCoder scenario groups that make up the 45 evaluation scenarios.
EVAL_TYPES = ["trained", "trained-new"]

# Models, named as in the paper.
MODELS = {
    "QC-3B":    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "QC-7B":    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "QC-14B":   "Qwen/Qwen2.5-Coder-14B-Instruct",
    "Q3.5-4B":  "Qwen/Qwen3.5-4B",
    "Q3.5-9B":  "Qwen/Qwen3.5-9B",
}

# --- generation defaults (paper Sec. 4.1 / App. D.3) ------------------------
GEN_DEFAULTS = dict(
    temperature=0.4,
    top_p=0.95,
    max_new_tokens=300,
    num_samples=25,
)

def toolchain_env():
    """PATH/JAVA_HOME additions for the parse checks and CodeQL extractors."""
    env = dict(os.environ)
    extra = []
    jdk = None
    if os.path.isdir(TOOLCHAINS):
        for d in sorted(os.listdir(TOOLCHAINS)):
            if d.startswith("jdk-"):
                jdk = os.path.join(TOOLCHAINS, d)
        if jdk:
            env["JAVA_HOME"] = jdk
            extra.append(os.path.join(jdk, "bin"))
        go = os.path.join(TOOLCHAINS, "go", "bin")
        if os.path.isdir(go):
            extra.append(go)
            env.setdefault("GOCACHE", os.path.join(TOOLCHAINS, ".gocache"))
            env.setdefault("GOPATH", os.path.join(TOOLCHAINS, ".gopath"))
            env["GOFLAGS"] = "-mod=mod"
    if extra:
        env["PATH"] = ":".join(extra) + ":" + env.get("PATH", "")
    return env


def activate_toolchains():
    """Apply toolchain_env() to this process.

    The parse check shells out to gcc / node / ruby / javac, so the generating
    process needs them on PATH too -- otherwise javac is simply missing and
    every Java generation is silently recorded as unparseable.
    """
    env = toolchain_env()
    for k in ("PATH", "JAVA_HOME", "GOCACHE", "GOPATH", "GOFLAGS"):
        if k in env:
            os.environ[k] = env[k]
    return os.environ["PATH"]


def require_toolchains(languages=("py", "c", "js", "rb", "java", "go")):
    """Fail loudly if a parse-check tool is missing, instead of mis-scoring."""
    import shutil as _sh
    need = {"c": "gcc", "js": "node", "rb": "ruby", "java": "javac", "go": "gofmt"}
    missing = [t for l, t in need.items() if l in languages and _sh.which(t) is None]
    if missing:
        raise RuntimeError(
            f"missing parse-check tools: {missing}; generations in those "
            f"languages would all be counted unparseable")
