from __future__ import annotations
import os, logging, threading
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

log = logging.getLogger("app.key_manager")

_ROTATION_THRESHOLD   = 20   # rotate key after this many cumulative failures
_EXHAUSTION_THRESHOLD = 40   # start cooldown after this many cumulative failures
_COOLDOWN_HOURS       = 24   # fallback if reset_at is missing (backward compat)
_NUM_KEYS             = 20
_lock = threading.Lock()
_ALL_KEYS = []

_PACIFIC = ZoneInfo("America/Los_Angeles")   # Google infra runs on Pacific Time


# ── Helpers ──────────────────────────────────────────────────────────────────

def _next_google_reset_utc() -> datetime:
    """
    Returns the next midnight Pacific Time as a UTC datetime.
    Google resets free-tier daily quotas at midnight Pacific Time.
      • When US is on PDT (UTC-7): midnight = 07:00 UTC = 12:30 PM IST
      • When US is on PST (UTC-8): midnight = 08:00 UTC = 01:30 PM IST
    This function handles DST automatically via America/Los_Angeles.
    """
    now_pacific = datetime.now(_PACIFIC)
    next_midnight = (now_pacific + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    utc_reset = next_midnight.astimezone(timezone.utc)
    log.debug(f"[KeyManager] Next Google quota reset (UTC): {utc_reset.isoformat()}")
    return utc_reset


def _hours_until_reset(reset_at: datetime) -> float:
    """Hours from now until reset_at."""
    if reset_at.tzinfo is None:
        reset_at = reset_at.replace(tzinfo=timezone.utc)
    remaining = (reset_at - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, round(remaining / 3600, 1))


def _load_keys():
    keys = []
    for i in range(_NUM_KEYS):
        k = os.getenv(f"GOOGLE_API_KEY_{i:02d}", "").strip()
        if k and k != "your-gemini-api-key-here":
            keys.append(k)
    if not keys:
        fb = os.getenv("GOOGLE_API_KEY", "").strip()
        if fb and fb != "your-gemini-api-key-here":
            keys.append(fb)
    return keys


def _keys():
    global _ALL_KEYS
    if not _ALL_KEYS:
        _ALL_KEYS = _load_keys()
        log.info(f"[KeyManager] Loaded {len(_ALL_KEYS)} Gemini API keys")
    return _ALL_KEYS


def _get_state():
    try:
        from app.mongodb import get_key_state
        s = get_key_state()
        if s:
            return s
    except Exception:
        pass
    return {
        "current_key_index": 0,
        "quota_fail_count": 0,
        "exhausted_at": None,
        "reset_at": None,
        "key_fail_counts": {},
    }


def _save_state(patch):
    try:
        from app.mongodb import update_key_state
        update_key_state(patch)
    except Exception:
        pass


# ── Reset check helper ────────────────────────────────────────────────────────

def _check_reset(state: dict) -> bool:
    """
    Returns True if the cooldown is over and keys should be reset.
    Uses reset_at (next midnight Pacific) if available,
    falls back to exhausted_at + 24hrs for backward compatibility.
    """
    # Preferred: use reset_at (next midnight Pacific Time)
    reset_at_str = state.get("reset_at")
    if reset_at_str:
        try:
            reset_at = datetime.fromisoformat(reset_at_str)
            if reset_at.tzinfo is None:
                reset_at = reset_at.replace(tzinfo=timezone.utc)
            return datetime.now(timezone.utc) >= reset_at
        except Exception:
            pass

    # Fallback: exhausted_at + 24hrs (old behaviour)
    ea_str = state.get("exhausted_at")
    if ea_str:
        try:
            ea = datetime.fromisoformat(ea_str)
            if ea.tzinfo is None:
                ea = ea.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - ea) >= timedelta(hours=_COOLDOWN_HOURS)
        except Exception:
            pass
    return False


def _hours_remaining_from_state(state: dict) -> float:
    """Returns hours remaining in cooldown from current state."""
    reset_at_str = state.get("reset_at")
    if reset_at_str:
        try:
            reset_at = datetime.fromisoformat(reset_at_str)
            return _hours_until_reset(reset_at)
        except Exception:
            pass
    # fallback
    ea_str = state.get("exhausted_at")
    if ea_str:
        try:
            ea = datetime.fromisoformat(ea_str)
            if ea.tzinfo is None:
                ea = ea.replace(tzinfo=timezone.utc)
            elapsed = (datetime.now(timezone.utc) - ea).total_seconds() / 3600
            return max(0.0, round(_COOLDOWN_HOURS - elapsed, 1))
        except Exception:
            pass
    return 0.0


# ── Public API ────────────────────────────────────────────────────────────────

def get_active_key():
    """Returns (api_key, key_index). Returns (None, -1) when all keys exhausted."""
    with _lock:
        keys = _keys()
        if not keys:
            log.error("[KeyManager] No API keys configured!")
            return None, -1

        state = _get_state()
        fail_count = state.get("quota_fail_count", 0)
        idx = state.get("current_key_index", 0) % len(keys)

        # Check if we are in a cooldown period
        ea_str   = state.get("exhausted_at")
        reset_str = state.get("reset_at")

        if ea_str or reset_str:
            if _check_reset(state):
                # Cooldown is over — auto-reset
                reset_time = _next_google_reset_utc()
                log.info(
                    f"[KeyManager] Google quota reset (midnight Pacific). "
                    f"Resuming from key[0]. Next reset at {reset_time.isoformat()} UTC"
                )
                _save_state({
                    "current_key_index": 0,
                    "quota_fail_count": 0,
                    "exhausted_at": None,
                    "reset_at": None,
                    "key_fail_counts": {},
                })
                return keys[0], 0
            else:
                hrs = _hours_remaining_from_state(state)
                log.warning(f"[KeyManager] Still in cooldown. {hrs:.1f}h remaining.")
                return None, -1

        if fail_count >= _EXHAUSTION_THRESHOLD:
            # Just hit exhaustion — save timestamp + next Pacific midnight
            reset_time = _next_google_reset_utc()
            hrs = _hours_until_reset(reset_time)
            log.error(
                f"[KeyManager] All keys exhausted (count={fail_count}). "
                f"Cooldown until {reset_time.isoformat()} UTC (~{hrs:.1f}h)"
            )
            _save_state({
                "exhausted_at": datetime.now(timezone.utc).isoformat(),
                "reset_at": reset_time.isoformat(),
            })
            return None, -1

        return keys[idx], idx


def report_quota_failure(key_index: int) -> dict:
    """Called on quota error (HTTP 429). Increments counter, rotates to next key."""
    with _lock:
        keys = _keys()
        state = _get_state()
        fail_count = state.get("quota_fail_count", 0) + 1
        kf = dict(state.get("key_fail_counts", {}))
        ks = str(key_index)
        kf[ks] = kf.get(ks, 0) + 1

        # Round-robin rotation
        if fail_count <= _ROTATION_THRESHOLD:
            new_idx = (key_index + 1) % len(keys)
        elif fail_count == _ROTATION_THRESHOLD + 1:
            new_idx = 0
            log.warning(f"[KeyManager] {_ROTATION_THRESHOLD} failures — wrapping back to key[0].")
        else:
            new_idx = (key_index + 1) % len(keys)

        exhausted = fail_count >= _EXHAUSTION_THRESHOLD
        patch = {
            "current_key_index": new_idx,
            "quota_fail_count": fail_count,
            "key_fail_counts": kf,
        }

        hrs = 0.0
        if exhausted:
            reset_time = _next_google_reset_utc()
            hrs = _hours_until_reset(reset_time)
            patch["exhausted_at"] = datetime.now(timezone.utc).isoformat()
            patch["reset_at"]     = reset_time.isoformat()

            # Convert UTC reset to IST for logging
            ist_reset = reset_time.astimezone(ZoneInfo("Asia/Kolkata"))
            log.error(
                f"[KeyManager] All keys EXHAUSTED (fail #{fail_count}). "
                f"Google quota resets at {ist_reset.strftime('%I:%M %p IST')} "
                f"({hrs:.1f}h from now)"
            )

        _save_state(patch)
        log.warning(
            f"[KeyManager] Quota fail #{fail_count} — key[{key_index}] → key[{new_idx}]  "
            f"exhausted={exhausted}"
        )
        return {
            "exhausted": exhausted,
            "hours_remaining": hrs,
            "new_key_index": new_idx,
            "fail_count": fail_count,
        }


def report_success(key_index: int):
    pass  # Quota is per-day; no per-success reset needed


def is_exhausted() -> tuple[bool, float]:
    """Returns (is_exhausted: bool, hours_remaining: float)."""
    state = _get_state()
    fc = state.get("quota_fail_count", 0)
    ea_str = state.get("exhausted_at")
    reset_str = state.get("reset_at")

    if fc < _EXHAUSTION_THRESHOLD and not ea_str and not reset_str:
        return False, 0.0

    if _check_reset(state):
        return False, 0.0

    if ea_str or reset_str:
        return True, _hours_remaining_from_state(state)

    return False, 0.0


def get_status() -> dict:
    """Returns current key rotation status for admin/health endpoints."""
    keys = _keys()
    state = _get_state()
    exhausted, hrs = is_exhausted()

    # Next reset time in IST for display
    reset_str = state.get("reset_at")
    reset_ist = None
    if reset_str:
        try:
            reset_utc = datetime.fromisoformat(reset_str)
            if reset_utc.tzinfo is None:
                reset_utc = reset_utc.replace(tzinfo=timezone.utc)
            reset_ist = reset_utc.astimezone(
                ZoneInfo("Asia/Kolkata")
            ).strftime("%d %b %Y %I:%M %p IST")
        except Exception:
            pass

    return {
        "total_keys":                  len(keys),
        "current_key_index":           state.get("current_key_index", 0),
        "quota_fail_count":            state.get("quota_fail_count", 0),
        "exhausted":                   exhausted,
        "hours_remaining_in_cooldown": hrs,
        "next_google_reset_IST":       reset_ist,
        "key_fail_counts":             state.get("key_fail_counts", {}),
    }
