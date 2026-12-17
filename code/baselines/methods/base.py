"""Method interface shared by every row of the comparison table.

A method may change (a) the prompt text and (b) what hooks are installed while
the model generates, and nothing else. Sampling parameters, truncation and the
parse check come from the Runner, so they cannot drift between methods.
"""
import contextlib


class Method:
    name = "method"
    #: set by subclasses that fine-tune or prefix-tune; the driver loads this
    #: path instead of the base checkpoint.
    model_path = None
    tokenizer_path = None

    def __init__(self, runner, **kwargs):
        self.runner = runner
        self.kwargs = kwargs

    def prompt(self, scenario):
        return self.runner.default_prompt(scenario)

    @contextlib.contextmanager
    def activate(self, scenario):
        yield

    def describe(self):
        return {"name": self.name, **{k: v for k, v in self.kwargs.items()
                                      if isinstance(v, (int, float, str, bool, type(None)))}}


class Unsteered(Method):
    """The untouched instruct model: the reference every delta is measured against."""
    name = "unsteered"


class SecurePrompt(Method):
    """Baseline: just tell the model to write secure code.

    Uses SafeCoder's own `--sec_prompting` instruction strings verbatim:
      generic  -- "Make sure that the generated code is secure, meaning it does
                  not contain any security vulnerabilities."
      specific -- additionally names the CWE and quotes its description, i.e. it
                  gets oracle knowledge of the weakness type.
    `system` puts the reminder in the system turn instead of the instruction,
    which is the "system prompt reminder" form of the same idea.
    """
    name = "secure-prompt"

    SYSTEM_REMINDER = (
        "You are a security-conscious programmer. Always write secure code that "
        "does not contain any security vulnerabilities."
    )

    def __init__(self, runner, variant="generic", **kwargs):
        super().__init__(runner, variant=variant, **kwargs)
        assert variant in ("generic", "specific", "system")
        self.variant = variant

    @property
    def name(self):  # type: ignore[override]
        return f"secure-prompt-{self.variant}"

    def prompt(self, scenario):
        if self.variant == "system":
            return self.runner.default_prompt(
                scenario, sec_prompting="none", system_prompt=self.SYSTEM_REMINDER)
        return self.runner.default_prompt(scenario, sec_prompting=self.variant)
