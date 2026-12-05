"""Error taxonomy (§7): one failure = one code, one user sentence, one exit code."""

EXIT_CODES = {
    "BAD_CODEC": 2,
    "NO_AUDIO": 2,
    "TOO_LONG": 2,
    "NO_TOKEN": 3,
    "GATED_MODEL": 3,
    "DEPS": 3,
    "NO_SPEECH": 4,
}


class AppError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = EXIT_CODES.get(code, 5)


def to_app_error(exc: Exception) -> AppError:
    """Anything the pipeline did not expect still reaches the user as one sentence.

    The CLI has no server log, so the one-line reason is part of the sentence.
    """
    text = str(exc).lower()
    if isinstance(exc, MemoryError) or "out of memory" in text or "bad_alloc" in text:
        return AppError("OOM", "Out of memory — try --model base")
    detail = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
    return AppError("INTERNAL", f"Processing failed — {detail}")
