import pytest

from app.infra.ratelimit.sliding_window import decide, window_start

W = 60  # janela de 60 s


def test_window_start_aligns_to_multiples_of_the_window() -> None:
    assert window_start(1000.0, W) == 960
    assert window_start(1019.9, W) == 1020 - W
    assert window_start(1020.0, W) == 1020


def test_allows_up_to_the_limit_inside_one_window() -> None:
    at_limit = decide(previous=0, current=10, now=1020 + 30, limit=10, window_seconds=W)
    over = decide(previous=0, current=11, now=1020 + 30, limit=10, window_seconds=W)

    assert at_limit.allowed is True
    assert at_limit.remaining == 0
    assert over.allowed is False


def test_previous_window_counts_by_the_fraction_still_inside() -> None:
    # 15 s depois da virada: 75% da janela anterior ainda "cabe" na janela deslizante.
    decision = decide(previous=8, current=3, now=1020 + 15, limit=10, window_seconds=W)

    assert decision.allowed is True  # 8 x 0,75 + 3 = 9
    assert decision.remaining == 1


def test_prevents_the_burst_at_the_window_boundary() -> None:
    # O defeito da janela fixa: 10 req no fim de um minuto + 10 no começo do próximo.
    # Logo depois da virada, a janela anterior ainda pesa ~100%: a rajada é bloqueada.
    decision = decide(previous=10, current=10, now=1020 + 1, limit=10, window_seconds=W)

    assert decision.allowed is False


def test_retry_after_is_when_the_estimate_drops_to_the_limit() -> None:
    # 10 x (1 - (15 + x)/60) + 5 = 10  →  x = 15 s
    decision = decide(previous=10, current=5, now=1020 + 15, limit=10, window_seconds=W)

    assert decision.allowed is False
    assert decision.retry_after_seconds == pytest.approx(15.0)
    # Conferindo: 15 s depois (30 s após a virada) a estimativa é exatamente o limite.
    assert decide(previous=10, current=5, now=1020 + 30, limit=10, window_seconds=W).allowed


def test_retry_after_waits_for_the_next_window_when_the_current_is_already_full() -> None:
    decision = decide(previous=0, current=11, now=1020 + 20, limit=10, window_seconds=W)

    assert decision.retry_after_seconds == pytest.approx(40.0)
    assert decision.reset_after_seconds == pytest.approx(40.0)


def test_allowed_requests_have_no_retry_after() -> None:
    assert (
        decide(previous=0, current=1, now=0, limit=10, window_seconds=W).retry_after_seconds is None
    )
