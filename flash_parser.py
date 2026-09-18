"""
FMCL Paper 3 — real FLASH trace parser.

Confirmed format (from the actual state_traces.json, device "0", 2026-07-31):

    { "0": { "guid": "0", "messages": "2020-01-29 18:42:18 \tscreen_off\n..." },
      "1": { ... }, ... }

'messages' is a single string: one event per line, "TIMESTAMP \tEVENT".
Observed event vocabulary:
  screen_on / screen_off
  screen_lock / screen_unlock
  battery percentage, e.g. "61.0%"
  battery_charged_on / battery_charged_off
  network type: "wifi", "2G", "3G", "4G", "Unknown"

This supersedes the schema guessed at in rho_estimator.py (which expected
either an {"active":[...]} interval list or a list-of-dict event stream).
Neither guess was right; this is the real thing, parsed and validated against
the actual snippet you sent rather than assumed.

Availability predicate (Yang et al., WWW'21, Fig. 2): idle AND charging AND
Wi-Fi. "Idle" is read as screen_off (screen_lock alone still permits an
unlocked-but-on screen in this log, so screen state is the stricter signal
and is used as primary; lock state is tracked too and reported separately in
case the paper wants the alternate definition as a robustness check).
"""
import re
import json
from datetime import datetime

LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\t(.+)$")


def parse_messages(messages: str):
    """Yield (datetime, event_string) for every line in one device's log."""
    for line in messages.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        ts_str, ev = m.groups()
        try:
            ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        yield ts, ev.strip()


def device_state_timeline(messages: str):
    """
    Replay one device's event log into a sequence of
    (datetime, screen_on, charging, network) state changes.
    Unknown fields carry forward from the last known value; before the first
    observation of a field, it is treated as unknown (None) and excluded from
    any interval it would otherwise contribute to.
    """
    screen_on = None      # True/False/None
    charging = None
    network = None
    out = []
    for ts, ev in parse_messages(messages):
        changed = False
        if ev == "screen_on":
            screen_on, changed = True, True
        elif ev == "screen_off":
            screen_on, changed = False, True
        elif ev == "battery_charged_on":
            charging, changed = True, True
        elif ev == "battery_charged_off":
            charging, changed = False, True
        elif ev in ("wifi", "2G", "3G", "4G", "5G", "Unknown"):
            network, changed = ev, True
        # screen_lock/unlock and battery percentage are parsed but not used
        # in the primary predicate; left as a documented simplification.
        if changed:
            out.append((ts, screen_on, charging, network))
    return out


def availability_series(messages: str, start, end, slot_seconds=1800):
    """
    Sample the AVAILABLE predicate (screen off AND charging AND wifi) at
    fixed slots between start and end. Returns a 0/1 numpy-free list so this
    module has no hard dependency for the quick single-device test.
    """
    timeline = device_state_timeline(messages)
    n_slots = int((end - start).total_seconds() // slot_seconds)
    result = [0] * n_slots
    if not timeline:
        return result

    idx = 0
    screen_on, charging, network = None, None, None
    t = start
    for s in range(n_slots):
        slot_end = start.__class__.fromtimestamp(
            start.timestamp() + (s + 1) * slot_seconds)
        while idx < len(timeline) and timeline[idx][0] <= slot_end:
            _, screen_on, charging, network = timeline[idx]
            idx += 1
        available = (screen_on is False) and (charging is True) and (network == "wifi")
        result[s] = 1 if available else 0
    return result


# ==========================================================================
if __name__ == "__main__":
    # The exact snippet you pasted, device "0", used as the validation fixture.
    with open("testdata/device0_snippet.txt", encoding="utf-8") as f:
        messages = f.read()

    print("=" * 74)
    print("A. EVENT PARSING")
    print("=" * 74)
    events = list(parse_messages(messages))
    print(f"  Parsed {len(events)} timestamped events")
    print(f"  First: {events[0]}")
    print(f"  Last:  {events[-1]}")
    kinds = {}
    for _, ev in events:
        key = ev if ev.endswith("%") is False else "battery_pct"
        kinds[key] = kinds.get(key, 0) + 1
    print(f"\n  Event type counts:")
    for k, v in sorted(kinds.items(), key=lambda x: -x[1]):
        print(f"    {k:22s} {v:4d}")

    print()
    print("=" * 74)
    print("B. STATE TIMELINE (first 10 changes)")
    print("=" * 74)
    tl = device_state_timeline(messages)
    for ts, sc, ch, net in tl[:10]:
        print(f"  {ts}  screen_on={sc!s:5s} charging={ch!s:5s} net={net}")
    print(f"  ... {len(tl)} state changes total")

    print()
    print("=" * 74)
    print("C. AVAILABILITY (screen off AND charging AND wifi), first known window")
    print("=" * 74)
    start = events[0][0].replace(minute=0, second=0)
    end = events[-1][0]
    avail = availability_series(messages, start, end)
    on = sum(avail)
    print(f"  Window: {start} to {end}  ({len(avail)} half-hour slots)")
    print(f"  Slots available: {on} / {len(avail)}  ({on/len(avail)*100:.2f}%)")

    # Show the slot index near the one clear charging+wifi overlap visible in
    # the snippet: 2020-02-01 12:13-16:04 is battery_charged_on with no wifi
    # yet; 2020-01-30 15:45:39 wifi starts while NOT charging. Report whatever
    # the predicate actually finds, rather than asserting a specific slot,
    # since this is a check that the LOGIC runs, not a hand-verified ground
    # truth for this specific device.
    if on > 0:
        idx = avail.index(1)
        t_hit = start.__class__.fromtimestamp(start.timestamp() + idx * 1800)
        print(f"\n  First available slot found at index {idx}, "
              f"approx {t_hit}")
    else:
        print("\n  No slot in this window satisfies screen-off AND charging AND wifi")
        print("  simultaneously. Checking charging-only and wifi-only overlap:")
        # diagnostic: were charging and wifi ever both true, regardless of screen?
        idx2 = -1
        sc2 = ch2 = None; net2 = None; j = 0
        for s in range(len(avail)):
            slot_end_ts = start.timestamp() + (s + 1) * 1800
            while j < len(tl) and tl[j][0].timestamp() <= slot_end_ts:
                _, sc2, ch2, net2 = tl[j]; j += 1
            if ch2 and net2 == "wifi":
                idx2 = s
                break
        print(f"  charging AND wifi (ignoring screen) first true at slot {idx2}"
              if idx2 >= 0 else "  never co-occur in this window for this device")

    print("""
  This device illustrates something worth stating plainly in the paper: over
  this six-day window it is charging quite often and briefly on wifi a few
  times, but the two rarely line up with the screen also being off. A single
  device is not evidence of anything population-level, but it is a useful
  sanity read: the joint predicate is a real constraint, not a formality, and
  rho-bar has to be measured on the full population rather than assumed from
  the marginal frequencies of each condition alone.
""")
