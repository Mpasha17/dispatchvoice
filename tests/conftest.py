import pytest

from dispatchvoice.agent.session import DispatchVoiceEngine


async def say(session, text, **kw):
    """Send an utterance and wait for its background memory writes."""
    r = await session.handle_utterance(text, **kw)
    await session.collect_memory_writes(r)
    return r


@pytest.fixture
def engine():
    return DispatchVoiceEngine(":memory:", "mock", reset=True)


@pytest.fixture
def store(engine):
    return engine.store
