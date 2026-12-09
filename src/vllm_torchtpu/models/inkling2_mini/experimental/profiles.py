"""Launch profiles, chosen with --additional-config '{"model_plan": {"profile": "<name>"}}'.

Each profile names a variant and the overrides it applies; the plan loader
resolves the name, so no knob needs its own environment variable."""

PROFILES = {
    "baseline": {"variant": "default", "overrides": {}},
}
