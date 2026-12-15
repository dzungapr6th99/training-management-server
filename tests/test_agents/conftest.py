"""Local-agent unit tests use explicit model plans and never contact a live server."""

import httpx
import pytest

from src.local_agent import fallback, training_read
from src.local_agent.config import LocalAgentSettings
from src.local_agent.routing import ROUTES


@pytest.fixture(autouse=True)
def isolate_local_agent(request, monkeypatch, tmp_path):
    if not request.node.path.name.startswith("test_local"):
        return
    for field in LocalAgentSettings.model_fields:
        if field.endswith("_enabled"):
            monkeypatch.setenv("LOCAL_AGENT_" + field.upper(), "false")
    monkeypatch.setenv("LOCAL_AGENT_DRAFT_DIR", str(tmp_path / "drafts"))

    def block_network(*args, **kwargs):
        pytest.fail("Local-agent unit test attempted real HTTP. Mock the model plan or use MockTransport.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block_network)


@pytest.fixture
def local_plan(monkeypatch):
    """Script capability and evidence choices separately; validate the offered schema."""
    def configure(capability, *evidence):
        calls = []

        def select(settings, question, sections, **kwargs):
            routing = "evaluation" in sections and "training_job" in sections
            selected = (capability,) if routing else evidence if sections else ()
            assert capability in ROUTES or capability == "outside_eval"
            assert selected == ("outside_eval",) or all(key in sections for key in selected), (selected, sections)
            calls.append({"routing": routing, "sections": tuple(sections), "selected": selected})
            plan, choices = kwargs.get("context_plan"), kwargs.get("context_choices") or []
            same = [c["id"] for c in choices if c["kind"] == capability]
            if routing and plan is not None and same:
                # Since workspace memory, follow-up history comes only from the workspace the model picks; a
                # scripted plan picks the latest one of the same kind, as the model does for a follow-up.
                plan.update(context_ids=same[:1], operation="update", training_start="keep")
            return selected

        monkeypatch.setattr(fallback, "select_sections", select)
        monkeypatch.setattr(training_read, "select_sections", select)
        return calls

    return configure
