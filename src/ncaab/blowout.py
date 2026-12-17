"""Widen lopsided projected margins.

The ratings are ridge fits: every team is pulled toward its starting point.
That pull compresses the extremes, so when a much stronger team plays a much
weaker one the projected margin comes out too small. Walk-forward, 2022-23 to
2026-27, the projected favorite beat the projection by +0.8 points when it was
favored by 15-20 and by +2.0 when favored by 20+ (men's blended margin; women's
stats margin +1.6 at 20+). Favorites of the closing line show no such gap
(+0.2 at 15+ points, -0.0 at 20+).

    margin' = margin + c * sign(margin) * max(|margin| - k, 0)

c and k were picked on 2022-23 and 2023-24, then scored once on 2024-25,
2025-26 and 2026-27 to Dec 14: the squared margin error fell in all six
season x league cells (men +0.19 to +1.17, women +0.49 to +3.19 points
squared). Games projected 15+ apart, 2025-26: RMSE 12.25 -> 12.17 (men),
13.08 -> 12.97 (women).

Win probabilities stay on the unwidened margin: the widening changed test log
loss by +0.0001 +- 0.0001, so MARGIN_SD and BLEND_SD keep their tuned values.
"""

from __future__ import annotations

# league -> (c, k): share of the margin beyond k points added back
STRETCH = {"men": (0.08, 8.0), "women": (0.10, 15.0)}


def widen(margin: float, league: str = "men") -> float:
    c, k = STRETCH.get(league, (0.0, 0.0))
    extra = abs(margin) - k
    if c == 0 or extra <= 0:
        return margin
    return margin + c * extra * (1.0 if margin > 0 else -1.0)
