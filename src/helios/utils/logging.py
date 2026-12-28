import logging
import sys

FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_handlers = []


class TqdmLoggingHandler(logging.Handler):
    """Console handler that prints through ``tqdm.write`` so log lines appear above live progress bars."""

    def emit(self, record):
        try:
            from tqdm import tqdm

            tqdm.write(self.format(record), file=sys.stdout)
        except Exception:
            self.handleError(record)


def setup_logging(log_file=None, level=logging.INFO, tqdm_console=False, stream=None):
    """Log to the console and, optionally, to ``log_file`` (appends). Safe to call again.

    With ``tqdm_console`` console lines go through ``tqdm.write`` so they do not
    break the training progress bars. The log file always gets plain lines.
    ``stream`` is the console stream (default stdout; inference logs to stderr so
    stdout carries only the generated text).
    """
    root = logging.getLogger()
    root.setLevel(level)

    for handler in _handlers:
        root.removeHandler(handler)
        handler.close()
    _handlers.clear()

    formatter = logging.Formatter(FORMAT, DATE_FORMAT)

    console = TqdmLoggingHandler() if tqdm_console else logging.StreamHandler(stream or sys.stdout)
    console.setFormatter(formatter)
    _handlers.append(console)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        _handlers.append(file_handler)

    for handler in _handlers:
        root.addHandler(handler)

    # Quiet chatty libraries
    for name in (
        "httpx",
        "httpcore",
        "urllib3",
        "huggingface_hub",
        "datasets",
        "fsspec",
        "filelock",
        "dvc",
        "dvclive",
        "scmrepo",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
