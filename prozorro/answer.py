"""An answer is text; an SQL answer may also carry the table it was written from.

`Answer` is a `str` subclass, so every consumer that only wants text (the router,
the CLI, the eval harness, conversation memory, Telegram splitting) keeps working
unchanged, while the bot can look for `.table` to attach a chart.
"""

import pandas as pd


class Answer(str):
    table: pd.DataFrame | None

    def __new__(cls, text: str, table: pd.DataFrame | None = None):
        obj = super().__new__(cls, text)
        obj.table = table
        return obj
