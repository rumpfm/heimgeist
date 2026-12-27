import time

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """No test reads or writes the user's Heimgeist folder or keychain (plug-in settings and keys), and none asks
    the container registry: the worker image of this version counts as published."""
    from heimgeist import __version__
    from heimgeist.remote import images, plugins, secrets
    from heimgeist.steps import training_remote

    monkeypatch.setenv("HEIMGEIST_HOME", str(tmp_path_factory.mktemp("home")))
    secrets.use_memory()
    training_remote.forget_catalog()
    images.forget()
    images._cache[plugins.WORKER_REPO] = (time.monotonic(), [__version__])
    images._digests[plugins.DEFAULT_IMAGE] = (time.monotonic(), "sha256:" + "a" * 64)
    yield
    training_remote.forget_catalog()
    images.forget()
