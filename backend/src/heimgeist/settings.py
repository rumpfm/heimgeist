import os
from pathlib import Path


def home_dir() -> Path:
    """Where Heimgeist keeps projects and caches. Override with HEIMGEIST_HOME."""
    return Path(os.environ.get("HEIMGEIST_HOME", Path.home() / "Heimgeist")).expanduser()


def projects_dir() -> Path:
    return home_dir() / "projects"


def cache_dir() -> Path:
    """Downloads shared by all projects (e.g. the IWSLT archive)."""
    return home_dir() / "cache"


def frontend_dist() -> Path:
    """Built frontend, when running from a source checkout."""
    env = os.environ.get("HEIMGEIST_FRONTEND_DIST")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"
