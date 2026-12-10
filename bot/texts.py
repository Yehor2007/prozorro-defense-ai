"""User-facing fixed texts and canned queries."""

from bot.keyboards import BTN_ANOMALY, BTN_RAG, BTN_SCHEMES, BTN_SQL

PLACEHOLDER_TEXT = "⏳ Шукаю в базі та аналізую тендери. Це може зайняти кілька секунд..."

ANOMALY_SCAN_QUERY = (
    "Хто з постачальників найчастіше виграє тендери в базі, і чи є серед "
    "них цінові аномалії або підозріло висока концентрація перемог?"
)
SPLITTING_SCAN_QUERY = "Чи є ознаки дроблення тендерів у базі?"

# Prompts shown after tapping a scheme button that needs a parameter the
# button tap itself can't supply — the user's next free-text reply is
# picked up by handle_query via _pending_mode, same mechanism as the
# BTN_SQL/BTN_RAG mode buttons.
SCHEME_PARAM_PROMPTS = {
    "monopoly": "Вкажіть замовника, якого перевірити на монополію постачальників:",
    "overpricing": "Вкажіть модель чи тип товару, який перевірити на переплату:",
}

WELCOME_TEXT = (
    "Привіт! Я аналізую державні закупівлі України, пов'язані з обороною та "
    "волонтерською підтримкою ЗСУ, на основі відкритих даних Prozorro.\n\n"
    "Скористайтесь кнопками нижче або пишіть напряму:\n"
    f"• {BTN_SQL} — підрахунки, суми, рейтинги постачальників\n"
    f"• {BTN_RAG} — пошук конкретних тендерів за темою\n"
    f"• {BTN_ANOMALY} — миттєва перевірка ринку на аномалії\n"
    f"• {BTN_SCHEMES} — цілеспрямований аудит: дроблення тендерів, "
    "монополії постачальників, переплати за конкретну модель товару\n\n"
    "Команди:\n"
    "/stats — швидка статистика бази\n"
    "/analyze <номер тендера> — детальний розбір одного тендера\n"
    "/schemes — те саме, що кнопка «Пошук схем»\n\n"
    "Я відповідаю лише на основі реальних даних, завантажених у базу, і "
    "чесно скажу, якщо їх недостатньо для відповіді — без вигадування "
    "цифр чи фактів."
)
