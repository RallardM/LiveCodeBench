"""GPU-free behaviour test for the answer-format nudge in AgentRunner.generate.

The 25 wrong-scoring items of the 2026-11-30 harness run were not formatting
lapses: the turn hit the per-turn output cap while still reasoning, so the final
message was empty. This test replays that event shape with a stubbed run_dsh and
checks that the runner now resumes the same session, says so in the reminder, and
grades whatever the second turn produced.

Run:  C:\\Python314\\python.exe bench\\_diag\\test_format_nudge.py
"""
import json
import os
import sys
import tempfile
import uuid

sys.path.insert(0, os.getcwd())
from lcbbench import harness_agent as ha  # noqa: E402


def ev(type_, **kw):
    d = {"type": type_}
    d.update(kw)
    return json.dumps(d)


def st(phase, **kw):
    return ev("status", phase=phase, **kw)


def stream(sid, think, final_text, kind):
    return "\n".join([
        ev("session", sessionId=sid, cwd="x"),
        st("turn_start"),
        st("step_start"),
        ev("thinking", text="r" * think),
        st("step_end", usage={"inputTokens": 7000, "outputTokens": 4096, "totalTokens": 11096}),
        st("turn_end", reason={"kind": kind}),
        ev("final", sessionId=sid, reason={"kind": kind}, text=final_text),
    ])


def stream_think(sid, thinking, final_text, kind):
    """Like `stream` but the thinking text is given verbatim (not repeated 'r's), so
    the thinking trace can carry an answer for the recovery cases."""
    return "\n".join([
        ev("session", sessionId=sid, cwd="x"),
        st("turn_start"),
        st("step_start"),
        ev("thinking", text=thinking),
        st("step_end", usage={"inputTokens": 7000, "outputTokens": 4096, "totalTokens": 11096}),
        st("turn_end", reason={"kind": kind}),
        ev("final", sessionId=sid, reason={"kind": kind}, text=final_text),
    ])


CUT_OFF = stream("session-test", 9000, "", "max-tokens")
PLAIN = stream("session-test", 100, "The answer is 42.", "completed")
# The nudge turn is also cut off, but the first turn's thinking trace already holds
# the answer: the runner should recover it and grade it (nudge_kind = "recovered").
RECOVER_FIRST = stream_think("session-test", "So the answer is \\boxed{42}.", "", "max-tokens")
RECOVER_SECOND = stream(None, 0, "", "max-tokens")


class FakeRun:
    """Stands in for run_dsh: first turn = `first`, nudge turn = `second`."""

    def __init__(self, first, second):
        self.first, self.second = first, second
        self.calls = []

    def __call__(self, cmd, tail, task_text, cwd, env, timeout_s):
        self.calls.append({"tail": list(tail), "task": task_text})
        if len(self.calls) == 1:
            return self.first, "", 0, False
        return self.second, "", 0, False


class Args:
    harness_cmd = "dsh"
    harness_patch = None
    harness_web = False
    harness_timeout = 10
    base_url = "http://127.0.0.1:1"
    harness_home = None
    harness_access = "full"


def make_runner(tmp):
    ha.server_context_window = lambda url: 65536
    ha.child_env = lambda a: {}
    return ha.AgentRunner(Args(), tmp, "model-id")


failures = []


def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{extra}]" if extra else ""))
    if not cond:
        failures.append(name)


CASES = [
    # first turn, nudge turn, label, option-C flags, expected nudge_kind,
    # expected format_missing, graded-text marker, first turn cut off at the cap?
    (CUT_OFF, stream(None, 0, "So the answer is \\boxed{42}.", "completed"),
     "cut off at the cap, then answers", {}, "truncated", False, "\\boxed{42}", True),
    (CUT_OFF, stream(None, 0, "I saved everything into a file.", "completed"),
     "cut off, nudge still without the format", {}, "truncated", True, "saved everything", True),
    (PLAIN, stream(None, 0, "Answer: \\boxed{42}", "completed"),
     "answered but wrong format (the old case)", {}, "format", False, "\\boxed{42}", False),
    (RECOVER_FIRST, RECOVER_SECOND,
     "nudge cut off too, answer recovered from thinking (option C on)",
     {"NUDGE_CAP_ENABLED": True, "RECOVERY_ENABLED": True}, "recovered", False, "\\boxed{42}", True),
    (RECOVER_FIRST, RECOVER_SECOND,
     "nudge cut off too, no recovery (default)", {}, "truncated", True, "", True),
]

for first, second, label, flags, want_kind, want_missing, want_out, first_cut in CASES:
    # mkdtemp creates the dir with mode 0o700, which the DSH workspace-write
    # sandbox seals (it rejects subdirectories inside such dirs). Use the default
    # mode so the runner's harness_events subdir can be created.
    tmp = os.path.join(tempfile.gettempdir(), "lcb-nudge-test-" + uuid.uuid4().hex[:8])
    os.makedirs(tmp, exist_ok=True)
    for name, val in flags.items():
        setattr(ha, name, val)
    nudge_cap = "cap-1024" if ha.NUDGE_CAP_ENABLED else "cap-12288"
    fake = FakeRun(first, second)
    ha.run_dsh = fake
    rec = make_runner(tmp).generate("math-easy-test", 0,
                                    [{"role": "user", "content": "What is 6*7?"}],
                                    4096, fmt=ha.fmt_for_kind("math"))
    a = rec["agent"]
    for name in flags:
        setattr(ha, name, False)
    print(f"\n== {label}")
    check("second turn is a nudge, not a fresh run",
          "--session-id" in fake.calls[1]["tail"], str(fake.calls[1]["tail"][-4:]))
    check("first turn keeps the item's cap", any("cap-4096" in t for t in fake.calls[0]["tail"]),
          str([t for t in fake.calls[0]["tail"] if "cap-" in t]))
    check(f"nudge turn uses the {nudge_cap} cap", any(nudge_cap in t for t in fake.calls[1]["tail"]),
          str([t for t in fake.calls[1]["tail"] if "cap-" in t]))
    check("one nudge recorded", a["format_nudged"] is True)
    check(f"nudge_kind == {want_kind}", a["nudge_kind"] == want_kind, repr(a["nudge_kind"]))
    check("cut-off reminder says do not redo the work",
          ("ran out of room" in fake.calls[1]["task"]) == first_cut)
    check("format reminder is still appended", "boxed{}" in fake.calls[1]["task"])
    check(f"format_missing == {want_missing}", a["format_missing"] is want_missing,
          repr(a["format_missing"]))
    if want_out:
        check(f"graded text contains the expected answer: {want_out!r}", want_out in rec["output"],
              repr(rec["output"][:50]))
    else:
        check("no recovery: graded text is empty", rec["output"] == "",
              repr(rec["output"][:50]))
    check("the cut-off turn stays visible in the record",
          a["truncated_turn"] == first_cut, repr(a["truncated_turn"]))
    check("reasoning volume recorded (thinking was invisible before)",
          a["thinking_chars"] == ha.parse_events(first)["thinking_chars"],
          repr(a["thinking_chars"]))
    check("turn count recorded", a["turns"] == 2, repr(a["turns"]))
    if want_kind == "recovered":
        check("recovered answer is used as the output", rec["output"] == "\\boxed{42}",
              repr(rec["output"][:50]))
    s = ha.agent_summary({rec["qid"]: rec})
    check("summary separates cut-off reminders",
          s["reminders_after_cut_off"] == (1 if first_cut else 0),
          repr(s["reminders_after_cut_off"]))
    check("summary counts recovered items",
          s["recovered"] == (1 if want_kind == "recovered" else 0),
          repr(s["recovered"]))
    check("summary counts cut-off items", s["cut_off_turns"] == (1 if first_cut else 0),
          repr(s["cut_off_turns"]))

print("\nfailures:", failures or "none")
sys.exit(1 if failures else 0)
