import asyncio
import re

from bot import app


def test_command_menu_is_valid_for_telegram():
    names = [c.command for c in app.COMMANDS]
    assert len(names) == len(set(names))
    for c in app.COMMANDS:
        assert re.fullmatch(r"[a-z0-9_]{1,32}", c.command)       # Telegram's rule
        assert 3 <= len(c.description) <= 256


def test_admin_only_health_is_not_advertised_but_everything_else_is_registered():
    names = {c.command for c in app.COMMANDS}
    assert "health" not in names
    assert {"start", "charts", "schemes", "stats", "analyze", "news", "id"} == names


def test_publishing_sends_the_menu_and_survives_a_telegram_error():
    class Bot:
        def __init__(self, fail=False):
            self.fail, self.sent = fail, None

        async def set_my_commands(self, commands):
            if self.fail:
                raise RuntimeError("telegram down")
            self.sent = commands

    ok = Bot()
    asyncio.run(app.publish_commands(ok))
    assert ok.sent == app.COMMANDS
    asyncio.run(app.publish_commands(Bot(fail=True)))   # must not raise
