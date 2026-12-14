"""Read shared paths and output filenames from the repository's paths.txt."""

from configparser import ConfigParser
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parents[1] / "paths.txt"
CONFIG = ConfigParser(interpolation=None)
with CONFIG_FILE.open(encoding="utf-8") as config_file:
    CONFIG.read_file(config_file)


def configured_path(name):
    """Resolve a default path relative to the shared configuration."""
    return CONFIG_FILE.parent / Path(CONFIG["paths"][name]).expanduser()


def output_name(name, **fields):
    """Return a path component within the selected run or output directory."""
    return CONFIG["layout"][name].format(**fields)
