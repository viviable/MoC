"""Registry of every method in the comparison."""
from .base import Method, Unsteered, SecurePrompt


def _lazy(name):
    """Import on demand so a run never pays for another baseline's deps."""
    if name == "sandoval":
        from .sandoval import SandovalSteering
        return SandovalSteering
    if name in ("layermd", "probemd", "causalmd"):
        from .yan_yao import LayerMD, ProbeMD, CausalMD
        return {"layermd": LayerMD, "probemd": ProbeMD, "causalmd": CausalMD}[name]
    if name == "sven":
        from .sven_prefix import SvenPrefix
        return SvenPrefix
    if name == "safecoder":
        from .safecoder_ft import SafeCoderFT
        return SafeCoderFT
    raise KeyError(name)


_EAGER = {
    "unsteered": Unsteered,
    "secure-prompt": SecurePrompt,
}

# "onset" is not implemented here: Onset Steering itself is run from its own
# repo (CSU-TrustLab/onset-steering), whose scorer also scores these baselines.
METHOD_NAMES = sorted(list(_EAGER) + [
    "sandoval", "layermd", "probemd", "causalmd", "sven", "safecoder",
])


def get_class(name):
    if name in _EAGER:
        return _EAGER[name]
    return _lazy(name)


def method_paths(name, model_name, **kwargs):
    """(model_path, tokenizer_path) a method wants loaded, or (None, None)."""
    cls = get_class(name)
    fn = getattr(cls, "paths", None)
    if fn is None:
        return None, None
    return fn(model_name, **kwargs)


def build_method(name, runner, **kwargs):
    kwargs.pop("model_name", None)
    return get_class(name)(runner, **kwargs)
