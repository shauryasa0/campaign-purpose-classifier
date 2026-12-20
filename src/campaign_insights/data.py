"""Synthetic campaign-asset generator.

Produces a realistic-looking export of marketing assets for a fictional campus
dining & housing marketing team. Every number is simulated; no real
organization's data is used.

Signal is deliberately imperfect: captions share generic filler, purposes borrow
each other's vocabulary, and a small share of labels are flipped, so a model
cannot reach 100% accuracy by memorising keywords.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import CHANNELS, PURPOSES

VOCAB = {
    "awareness": [
        "meet our new dining hall", "did you know", "sustainability update", "behind the scenes",
        "now open", "locally sourced", "our chefs", "new menu items", "allergen friendly options",
        "zero waste initiative", "introducing", "fresh look", "campus favorite",
    ],
    "promotion": [
        "limited time offer", "half off", "buy one get one", "use code", "discount",
        "deal of the week", "save on meal plans", "free drink with", "happy hour pricing",
        "flash sale", "dining dollars bonus", "student special", "ends friday",
    ],
    "event": [
        "join us this thursday", "rsvp", "pop up", "tasting night", "live music",
        "move in day", "trivia night", "cooking demo", "food truck rally", "doors open at",
        "save the date", "community dinner", "residence hall bbq",
    ],
    "engagement": [
        "tag a friend", "vote for your favorite", "comment below", "caption this",
        "poll", "share your pic", "which one are you", "giveaway", "tell us",
        "photo contest", "duet this", "this or that", "drop an emoji",
    ],
    "recruitment": [
        "now hiring", "student jobs", "apply today", "flexible shifts", "join our team",
        "resident assistant applications", "paid training", "work where you live",
        "hiring line cooks", "earn while you learn", "info session", "positions open",
        "career fair",
    ],
}

FILLER = [
    "on campus", "this week", "for students", "link in bio", "see you there", "don't miss it",
    "at the commons", "north campus", "west village", "all quarter", "stay tuned", "huskies",
    "dining", "housing", "residents", "community",
]

FORMATS = ["image", "carousel", "video", "story", "newsletter", "banner"]

# Purpose-level priors (rows: purpose, cols: CHANNELS / FORMATS) that give metadata real signal.
CHANNEL_PRIOR = {
    "awareness":   [0.30, 0.20, 0.15, 0.15, 0.20],
    "promotion":   [0.25, 0.15, 0.10, 0.30, 0.20],
    "event":       [0.35, 0.20, 0.25, 0.10, 0.10],
    "engagement":  [0.40, 0.40, 0.15, 0.02, 0.03],
    "recruitment": [0.15, 0.10, 0.20, 0.25, 0.30],
}
FORMAT_PRIOR = {
    "awareness":   [0.30, 0.25, 0.25, 0.10, 0.05, 0.05],
    "promotion":   [0.30, 0.10, 0.15, 0.15, 0.15, 0.15],
    "event":       [0.30, 0.10, 0.15, 0.35, 0.05, 0.05],
    "engagement":  [0.20, 0.20, 0.40, 0.18, 0.01, 0.01],
    "recruitment": [0.30, 0.10, 0.10, 0.05, 0.20, 0.25],
}
PURPOSE_MIX = [0.26, 0.22, 0.22, 0.18, 0.12]

BASE_CTR = {"awareness": 0.012, "promotion": 0.028, "event": 0.020, "engagement": 0.010, "recruitment": 0.018}
BASE_ER = {"awareness": 0.035, "promotion": 0.030, "event": 0.045, "engagement": 0.080, "recruitment": 0.020}
CHANNEL_IMPRESSIONS = {"instagram": 4200, "tiktok": 6500, "facebook": 1800, "email": 9000, "web": 3000}
FORMAT_LIFT = {"image": 1.0, "carousel": 1.15, "video": 1.35, "story": 0.9, "newsletter": 0.85, "banner": 0.7}

EMAIL_WEB_FORMATS = {"email": ["newsletter", "banner", "image"], "web": ["banner", "image", "carousel"]}
SOCIAL_FORMATS = ["image", "carousel", "video", "story"]


def _caption(rng: np.random.Generator, purpose: str) -> str:
    n_core = rng.integers(1, 4)
    n_filler = rng.integers(1, 4)
    n_borrow = rng.binomial(2, 0.35)  # vocabulary bleed from other purposes
    others = [p for p in PURPOSES if p != purpose]
    parts = list(rng.choice(VOCAB[purpose], n_core, replace=False))
    parts += list(rng.choice(FILLER, n_filler, replace=False))
    for _ in range(n_borrow):
        parts.append(rng.choice(VOCAB[rng.choice(others)]))
    rng.shuffle(parts)
    return " ".join(parts)


def _format_for(rng: np.random.Generator, purpose: str, channel: str) -> str:
    allowed = EMAIL_WEB_FORMATS.get(channel, SOCIAL_FORMATS)
    probs = np.array([FORMAT_PRIOR[purpose][FORMATS.index(f)] for f in allowed]) + 1e-3
    return rng.choice(allowed, p=probs / probs.sum())


def generate_assets(n_assets: int = 5000, seed: int = 42, label_noise: float = 0.04,
                    start: str = "2025-09-01", days: int = 270) -> pd.DataFrame:
    """Return a DataFrame of synthetic campaign assets with performance metrics."""
    rng = np.random.default_rng(seed)
    n_campaigns = max(1, n_assets // 12)
    campaign_purpose = rng.choice(PURPOSES, n_campaigns, p=PURPOSE_MIX)
    campaign_start = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n_campaigns), unit="D")

    rows = []
    for i in range(n_assets):
        c = rng.integers(0, n_campaigns)
        # Most assets share their campaign's purpose; some campaigns are mixed.
        purpose = campaign_purpose[c] if rng.random() < 0.85 else rng.choice(PURPOSES, p=PURPOSE_MIX)
        channel = rng.choice(CHANNELS, p=CHANNEL_PRIOR[purpose])
        fmt = _format_for(rng, purpose, channel)
        posted = campaign_start[c] + pd.Timedelta(days=int(rng.integers(0, 21)),
                                                  hours=int(rng.choice(np.arange(7, 23))))
        hour_lift = 1.25 if 17 <= posted.hour <= 21 else 1.0
        weekend_lift = 1.1 if posted.day_of_week >= 5 else 1.0

        impressions = int(rng.lognormal(np.log(CHANNEL_IMPRESSIONS[channel]), 0.6) * FORMAT_LIFT[fmt])
        ctr = BASE_CTR[purpose] * FORMAT_LIFT[fmt] * hour_lift * rng.lognormal(0, 0.35)
        er = BASE_ER[purpose] * FORMAT_LIFT[fmt] * weekend_lift * rng.lognormal(0, 0.35)
        if channel in ("email", "web"):
            er *= 0.25  # few likes/comments outside social
        clicks = rng.binomial(impressions, min(ctr, 0.5))
        engagements = rng.binomial(impressions, min(er, 0.6))
        reach = int(impressions * rng.uniform(0.55, 0.9))

        label = purpose
        if rng.random() < label_noise:
            label = rng.choice([p for p in PURPOSES if p != purpose])

        rows.append({
            "asset_id": f"A{i:05d}",
            "campaign_id": f"C{c:04d}",
            "posted_at": posted,
            "channel": channel,
            "format": fmt,
            "caption": _caption(rng, purpose),
            "has_cta_link": bool(rng.random() < {"promotion": .8, "recruitment": .85, "event": .6}.get(purpose, .3)),
            "impressions": impressions,
            "reach": reach,
            "clicks": int(clicks),
            "engagements": int(engagements),
            "spend_usd": round(float(rng.gamma(2, 15)) if rng.random() < 0.3 else 0.0, 2),
            "purpose": label,
        })
    return pd.DataFrame(rows).sort_values("posted_at").reset_index(drop=True)
