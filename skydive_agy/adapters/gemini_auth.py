"""Resolve the Gemini key without copying it into files or child processes."""

import os


def resolve_gemini_api_key(api_key: str | None = None) -> str:
    if api_key is not None:
        return api_key.strip()
    # Explicit process overrides (including an empty value) take precedence.
    if "GEMINI_API_KEY" in os.environ:
        return os.environ["GEMINI_API_KEY"].strip()
    if os.name != "nt":
        return ""

    # A launcher opened before setx won't inherit the new user environment.
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
            value, kind = winreg.QueryValueEx(env, "GEMINI_API_KEY")
    except OSError:
        return ""
    return value.strip() if kind in (winreg.REG_SZ, winreg.REG_EXPAND_SZ) else ""
