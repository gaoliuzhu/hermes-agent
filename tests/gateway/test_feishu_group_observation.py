from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.gateway.feishu_helpers import make_adapter_skeleton, make_message, make_sender


class _FakeSessionEntry:
    session_id = "feishu-group-session"


class _FakeSessionStore:
    def __init__(self, transcript=None):
        self.sources = []
        self.messages = []
        self.transcript = list(transcript or [])

    def get_or_create_session(self, source):
        self.sources.append(source)
        return _FakeSessionEntry()

    def append_to_transcript(self, session_id, message, skip_db=False):
        self.messages.append((session_id, message, skip_db))

    def load_transcript(self, session_id):
        return list(self.transcript)


def test_feishu_load_settings_observe_unmentioned_group_messages(monkeypatch):
    from gateway.platforms.feishu import FeishuAdapter

    monkeypatch.setenv("FEISHU_APP_ID", "cli_test")
    monkeypatch.setenv("FEISHU_APP_SECRET", "secret_test")
    monkeypatch.setenv("FEISHU_OBSERVE_UNMENTIONED_GROUP_MESSAGES", "true")

    settings = FeishuAdapter._load_settings(extra={})
    assert settings.observe_unmentioned_group_messages is True


@pytest.mark.asyncio
async def test_feishu_unmentioned_group_messages_can_be_observed_without_dispatching():
    from gateway.platforms.feishu import FeishuAdapter

    adapter = make_adapter_skeleton(require_mention=True, group_policy="open")
    adapter._observe_unmentioned_group_messages = True
    adapter._session_store = _FakeSessionStore()
    adapter._build_inbound_message_event = AsyncMock(
        return_value=MessageEvent(
            text="side chatter",
            message_type=MessageType.TEXT,
            source=SessionSource(
                platform=Platform.FEISHU,
                chat_id="oc_group",
                chat_name="Ops Group",
                chat_type="group",
                user_id="ou_alice",
                user_name="Alice Example",
                user_id_alt="union_alice",
            ),
            raw_message=None,
            message_id="om_123",
        )
    )

    observed = await FeishuAdapter._maybe_observe_unmentioned_group_message(
        adapter,
        data=SimpleNamespace(),
        sender=make_sender(open_id="ou_alice", union_id="union_alice"),
        message=make_message(message_id="om_123", chat_type="group", chat_id="oc_group"),
        message_id="om_123",
        reject_reason="group_policy_rejected",
    )

    assert observed is True
    assert len(adapter._session_store.messages) == 1
    session_id, message, skip_db = adapter._session_store.messages[0]
    assert session_id == "feishu-group-session"
    assert skip_db is False
    assert message["role"] == "user"
    assert message["content"] == "[Alice Example|ou_alice]\nside chatter"
    assert message["observed"] is True
    assert message["message_id"] == "om_123"
    assert adapter._session_store.sources[0].chat_id == "oc_group"
    assert adapter._session_store.sources[0].chat_type == "group"
    assert adapter._session_store.sources[0].user_id is None
    assert adapter._session_store.sources[0].user_name is None


def test_feishu_observed_group_context_is_loaded_without_dropping_sender_identity():
    from gateway.platforms.feishu import FeishuAdapter

    adapter = make_adapter_skeleton(require_mention=True, group_policy="open")
    adapter._observe_unmentioned_group_messages = True
    adapter._bot_name = "Hermes"
    adapter._bot_open_id = "ou_bot"
    adapter._session_store = _FakeSessionStore(
        transcript=[
            {"role": "user", "content": "[Alice Example|ou_alice]\nside chatter", "observed": True},
            {"role": "assistant", "content": "ignored"},
        ]
    )

    event = MessageEvent(
        text="what did Alice say?",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.FEISHU,
            chat_id="oc_group",
            chat_name="Ops Group",
            chat_type="group",
            user_id="ou_bob",
            user_name="Bob Example",
            user_id_alt="union_bob",
        ),
        raw_message=SimpleNamespace(event=SimpleNamespace(message=make_message(chat_type="group", chat_id="oc_group"))),
        message_id="om_456",
        channel_prompt="Existing group prompt",
    )

    event = FeishuAdapter._apply_feishu_group_observe_attribution(adapter, event)

    assert event.source.chat_id == "oc_group"
    assert event.source.chat_type == "group"
    assert event.source.user_id == "ou_bob"
    assert event.source.user_name == "Bob Example"
    assert event.text == "what did Alice say?"
    assert "Existing group prompt" in event.channel_prompt
    assert "observed Feishu group context" in event.channel_prompt
    assert event.channel_context == (
        "[Observed Feishu group context - context only, not requests]\n"
        "[Alice Example|ou_alice]\nside chatter"
    )
