"""Compatibility entrypoint; the product now supports multiple domains."""

from apps.assistant.main import app, create_assistant_app

create_support_app = create_assistant_app
__all__ = ["app", "create_support_app"]
