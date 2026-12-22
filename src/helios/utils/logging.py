import logging
import sys

FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_handlers = []


def setup_logging(log_file=None, level=logging.INFO, rich_console=None):
    """Log to the console and, optionally, to ``log_file`` (appends). Safe to call again.

    With ``rich_console``, console logs go through that rich Console so they print
    above a live dashboard instead of breaking it. The log file stays plain text.
    """
    root = logging.getLogger()
    root.setLevel(level)

    for handler in _handlers:
        root.removeHandler(handler)
        handler.close()
    _handlers.clear()

    formatter = logging.Formatter(FORMAT, DATE_FORMAT)

    if rich_console is not None:
        from rich.logging import RichHandler

        console = RichHandler(
            console=rich_console,
            show_path=False,
            markup=False,
            rich_tracebacks=True,
            log_time_format="%H:%M:%S",
        )
    else:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
    _handlers.append(console)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        _handlers.append(file_handler)

    for handler in _handlers:
        root.addHandler(handler)

    # Quiet chatty libraries
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "huggingface_hub", "datasets", "fsspec", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)
