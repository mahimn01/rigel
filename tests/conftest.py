"""Holds the checks that need the GPU back until nobody else uses it and 3 GB are free, and keeps their place in rigel's
queue while they run. On 23 December 2026 several of them at once, next to a big job, made macOS stop that job's work."""

import os
from collections.abc import Generator
from contextlib import ExitStack

import pytest

from rigel import gpu

WITHOUT = {"test_beginnings.py", "test_gpu.py"}  # these only use the processor
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"  # transformers 5.27.1 loads a model with several threads, which can block each other for ever


@pytest.hookimpl(wrapper=True)
def pytest_runtestloop(session: pytest.Session) -> Generator[None, object, object]:
    if session.config.option.collectonly or {item.path.name for item in session.items} <= WITHOUT:
        return (yield)
    with ExitStack() as held:
        with session.config.pluginmanager.getplugin("capturemanager").global_and_fixture_disabled():  # so that one can see what it waits for
            held.enter_context(gpu.turn("rigel's checks", need=3, quiet=3))
        return (yield)
