"""Схема правил приложения из retrain/moves.py и retrain/player.py."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw():
    ink, teal, muted, orange = "#14363D", "#006B62", "#405D63", "#A5461B"
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(800, 0))
    ax.axis("off")

    def box(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=13",
                                   facecolor=color, edgecolor="none"))

    def text(x, y, label, size=14, color=ink, bold=False, align="left"):
        ax.text(x, y, label, ha=align, va="center", color=color, fontsize=size,
                fontweight="bold" if bold else "normal", fontfamily="DejaVu Sans")

    def arrow(x, y, x2, y2):
        ax.add_patch(FancyArrowPatch((x, y), (x2, y2), arrowstyle="-|>", color=teal,
                                     mutation_scale=17, linewidth=1.8))

    text(18, 30, "Как агент переходит от вопросов к гипотезе", 23, ink, True)
    text(1180, 31, "ЛИМИТ   15 ВОПРОСОВ", 12, teal, True, "right")
    text(18, 85, "01    ПОИСК ДЕТАЛИ", 14, teal, True)
    text(1180, 85, "Числа обозначают номер следующего вопроса", 13, muted, align="right")
    for x, interval, first, second in (
        (18, "1–4", "Только признаки", "Три варианта для Qwen"),
        (420, "5–11", "Можно проверить лидера", "Если его вес ≥ 20 %"),
        (822, "12–13", "Можно проверить лидера", "При любом весе"),
    ):
        box(x, 112, 360, 132, "#E4F3EF")
        text(x+20, 145, interval, 19, teal, True)
        text(x+20, 185, first, 14, ink, True)
        text(x+20, 217, second, 13, muted)
    for x in (381, 783):
        arrow(x, 178, x+36, 178)
    text(18, 279, "Ход поиска", 14, ink, True)
    text(252, 279, "Агент отбирает варианты   →   Qwen выбирает и задаёт вопрос   →   Игрок отвечает", 13, muted)
    box(18, 307, 1164, 117, "#F2F6F6")
    text(38, 336, "Признак", 14, teal, True)
    text(252, 336, "Пересчёт весов по Байесу. После 6-го ответа — поправка на одну возможную ошибку.", 13)
    text(38, 371, "Деталь · нет", 14, teal, True)
    text(252, 371, "Убираем эту деталь из списка и пересчитываем доли остальных.", 13)
    text(38, 405, "Деталь · да", 14, teal, True)
    text(252, 405, "Оставляем только подтверждённую деталь и сразу переходим к причинам.", 13)
    arrow(38, 431, 38, 483)
    text(62, 457, "Деталь подтверждена или получено 13 ответов. Во втором случае берём лидера.", 14, teal, True)
    text(18, 513, "02    УТОЧНЕНИЕ ПРИЧИНЫ", 14, teal, True)
    box(18, 540, 689, 160, "#FAF0E7")
    text(38, 574, "Qwen может спросить о причине", 16, orange, True)
    text(38, 611, "Есть минимум две непроверенные причины и остались ходы.", 13)
    text(38, 645, "«Нет» исключает причину. «Да» завершает опрос.", 13)
    text(38, 678, "Вместо вопроса модель уже может выбрать гипотезу.", 13)
    arrow(710, 620, 756, 620)
    box(760, 540, 422, 160, "#143E41")
    text(780, 574, "Только гипотезы", 16, "white", True)
    text(780, 611, "Причина подтверждена,", 13, "white")
    text(780, 645, "осталась одна причина или ни одной", 13, "white")
    text(780, 678, "или получено 15 ответов.", 13, "white")
    text(18, 751, "03    ФИНАЛ", 14, teal, True)
    text(188, 751, "Qwen выбирает допустимую версию для этой детали. Возможен ответ без причины.", 14, ink)
    return fig


if __name__ == "__main__":
    draw().savefig(Path(__file__).with_suffix(".png"), dpi=160)
