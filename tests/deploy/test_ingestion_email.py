"""Tests for portable ingestion email rendering."""

from __future__ import annotations

import sys

from deploy.ingestion import send_email


def test_email_includes_plain_fallback_and_escaped_preformatted_html(
    monkeypatch,
) -> None:
    sent_messages = []

    class FakeSMTP:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def starttls(self, **_kwargs) -> None:
            pass

        def login(self, *_args) -> None:
            pass

        def send_message(self, message) -> None:
            sent_messages.append(message)

    monkeypatch.setattr(send_email.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_TO", "recipient@example.test")
    monkeypatch.setenv("EMAIL_FROM", "sender@example.test")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "send_email.py",
            "--status",
            "SUCCESS",
            "--exit-code",
            "0",
            "--started-at",
            "start",
            "--finished-at",
            "finish",
            "--detail",
            "completed <all> & preserved spacing",
        ],
    )

    send_email.main()

    assert len(sent_messages) == 1
    message = sent_messages[0]
    assert "completed <all> & preserved spacing\n\nStarted: start" in (
        message.get_body(("plain",)).get_content()
    )
    html_body = message.get_body(("html",)).get_content()
    assert 'white-space: pre;' in html_body
    assert "completed &lt;all&gt; &amp; preserved spacing" in html_body
