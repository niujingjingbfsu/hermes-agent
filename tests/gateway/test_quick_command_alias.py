"""Tests for quick_commands ``type: alias`` dispatch in the messaging gateway.

Aliases that target a built-in slash command (e.g. ``/model``) must
be re-dispatched through the canonical command handler, mirroring the
CLI behaviour in ``cli.py`` (``return self.process_command(...)``).

Before the fix, ``gateway/run.py`` set ``command`` to the entire alias
target string (``"model claude-sonnet-4-6 --provider ..."``) and
"fell through to normal command dispatch" — but the canonical
if-ladder runs *above* the quick_commands block, so the rewritten
command only reached the plugin / skill / unknown-command checks
below, surfacing as ``Unknown command`` to the user.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner(quick_commands: dict) -> "GatewayRunner":
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
        quick_commands=quick_commands,
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock()
    runner._draining = False
    return runner


@pytest.mark.asyncio
async def test_alias_to_builtin_command_redispatches():
    """``/sonnet`` aliased to ``/model ...`` must reach the model handler,
    not surface as ``Unknown command``."""
    runner = _make_runner(
        {
            "sonnet": {
                "type": "alias",
                "target": "/model claude-sonnet-4-6 --provider aicodewith-claude",
            }
        }
    )
    runner._handle_model_command = AsyncMock(return_value="✓ Model switched")
    runner._run_agent = AsyncMock(
        side_effect=AssertionError(
            "alias to /model leaked through to the agent loop"
        )
    )

    result = await runner._handle_message(_make_event("/sonnet"))

    assert result == "✓ Model switched"
    runner._handle_model_command.assert_awaited_once()
    # Verify the rewritten event reached the handler with the full target.
    rewritten_event = runner._handle_model_command.await_args.args[0]
    assert rewritten_event.text.startswith("/model claude-sonnet-4-6")
    assert "--provider aicodewith-claude" in rewritten_event.text
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_alias_loop_is_capped():
    """A self-referential alias (/foo -> /foo) must not infinite-recurse."""
    runner = _make_runner(
        {"foo": {"type": "alias", "target": "/foo"}}
    )
    runner._run_agent = AsyncMock()

    result = await runner._handle_message(_make_event("/foo"))

    assert result is not None
    assert "too deep" in result.lower()
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_alias_passes_through_user_args():
    """User args after ``/sonnet`` must be appended to the rewritten target."""
    runner = _make_runner(
        {
            "sonnet": {
                "type": "alias",
                "target": "/model claude-sonnet-4-6 --provider aicodewith-claude",
            }
        }
    )
    runner._handle_model_command = AsyncMock(return_value="ok")
    runner._run_agent = AsyncMock()

    await runner._handle_message(_make_event("/sonnet --global"))

    rewritten_event = runner._handle_model_command.await_args.args[0]
    assert "--global" in rewritten_event.text
