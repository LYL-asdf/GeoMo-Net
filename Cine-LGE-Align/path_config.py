from configparser import ConfigParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def configured_paths(config_path=ROOT / "paths.txt"):
    config_path = Path(config_path).resolve()
    config = ConfigParser(interpolation=None)
    with config_path.open(encoding="utf-8") as stream:
        config.read_file(stream)
    return {
        key: (config_path.parent / value).resolve()
        for key, value in config["paths"].items()
    }
