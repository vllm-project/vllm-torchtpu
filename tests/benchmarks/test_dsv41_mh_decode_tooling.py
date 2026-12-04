"""Host-only tests for the DSv4.1 multi-host decode tooling (no torch, no TPU).

- prefix_cache_probe.expected_cached_tokens: the 1024-token hit granularity that
  explains cached_tokens == 0 for the 1,000-token benchmark prompts.
- launch_dsv41_mh_decode.sh: MH_TCMALLOC opt-in preload block.
"""
import importlib.util
import os
import re
import subprocess
import tempfile
import unittest

_MH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                   "benchmarks", "dsv41_tpu7x", "scripts", "mh")


def _load_probe():
    spec = importlib.util.spec_from_file_location(
        "prefix_cache_probe", os.path.join(_MH, "prefix_cache_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ExpectedCachedTokensTest(unittest.TestCase):
    def setUp(self):
        self.p = _load_probe()

    def test_bench_prompt_never_hits(self):
        # ctx=1000 (every mh8 run): the whole prompt is below one hit unit.
        self.assertEqual(self.p.expected_cached_tokens(1000, 1000), 0)
        # Shared header+body across salts was 972 tokens (mh8_l1/cache_probe.txt).
        self.assertEqual(self.p.expected_cached_tokens(1000, 972), 0)

    def test_boundary(self):
        self.assertEqual(self.p.expected_cached_tokens(1024, 1024), 0)  # last token never cached
        self.assertEqual(self.p.expected_cached_tokens(1025, 1025), 1024)
        self.assertEqual(self.p.expected_cached_tokens(2048, 2048), 1024)
        self.assertEqual(self.p.expected_cached_tokens(2049, 2049), 2048)

    def test_shared_prefix_bounds_hit(self):
        self.assertEqual(self.p.expected_cached_tokens(2100, 2060), 2048)
        self.assertEqual(self.p.expected_cached_tokens(2100, 1500), 1024)
        self.assertEqual(self.p.expected_cached_tokens(3100, 1023), 0)

    def test_common_prefix_len(self):
        self.assertEqual(self.p.common_prefix_len([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(self.p.common_prefix_len([1, 2], [1, 2, 3]), 2)
        self.assertEqual(self.p.common_prefix_len([], [1]), 0)

    def test_plan_orders_cold_before_repeat_and_shared(self):
        kinds = [k for _, _, _, k in self.p.plan([1100, 2100])]
        self.assertEqual(kinds, ["cold", "repeat", "shared"] * 2)


class LauncherTcmallocTest(unittest.TestCase):
    LAUNCHER = os.path.join(_MH, "launch_dsv41_mh_decode.sh")

    def _block(self):
        with open(self.LAUNCHER) as fh:
            src = fh.read()
        m = re.search(r"^export LD_PRELOAD=/workspace/metadata_hook\.so\n.*?^fi\n", src, re.S | re.M)
        self.assertIsNotNone(m)
        return m.group(0)

    def _run(self, block, env_extra):
        script = block + 'echo "LD_PRELOAD=$LD_PRELOAD"\necho "DECOMMIT=${TCMALLOC_AGGRESSIVE_DECOMMIT:-}"\n'
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env_extra}
        out = subprocess.run(["bash", "-c", "set -uo pipefail\n" + script], env=env,
                             capture_output=True, text=True, check=True).stdout
        return dict(l.split("=", 1) for l in out.splitlines() if l.startswith(("LD_PRELOAD=", "DECOMMIT=")))

    def test_syntax(self):
        subprocess.run(["bash", "-n", self.LAUNCHER], check=True)

    def test_default_off_keeps_preload(self):
        r = self._run(self._block(), {})
        self.assertEqual(r["LD_PRELOAD"], "/workspace/metadata_hook.so")
        self.assertEqual(r["DECOMMIT"], "")

    def test_opt_in_appends_existing_lib(self):
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            block = self._block().replace("/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4", f.name)
            r = self._run(block, {"MH_TCMALLOC": "1"})
            self.assertEqual(r["LD_PRELOAD"], f"/workspace/metadata_hook.so:{f.name}")
            self.assertEqual(r["DECOMMIT"], "true")

    def test_opt_in_missing_lib_is_noop(self):
        block = self._block()
        for c in ("/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4",
                  "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"):
            block = block.replace(c, "/nonexistent/" + os.path.basename(c))
        r = self._run(block, {"MH_TCMALLOC": "1"})
        self.assertEqual(r["LD_PRELOAD"], "/workspace/metadata_hook.so")


if __name__ == "__main__":
    unittest.main()
