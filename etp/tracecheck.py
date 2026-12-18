"""Audit pair lineage and qualified deliveries directly from a saved event stream."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path

from .model import decay, load_workload, network, purify, swap, trace_id
from .validate import check, equal


def records(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


def audit(folder):
    info = json.loads((folder / "result.json").read_text(encoding="utf8"))
    c, r = info["config"], info["metrics"]
    reqs = load_workload(folder / "requests.jsonl")
    check(trace_id(reqs) == r["trace_id"], "Request digest mismatch")
    start, dt = c["warmup_ms"] * 1000, c["duration_ms"] * 1000
    graph = network(c)
    edges = set(graph.edges)
    step = round(1e6 / c["link_hz"])
    now = -1
    status, live, plans, release, handoffs = {}, {}, {}, {}, {}
    seen, used = set(), set()
    slots, held, routes = Counter(), {}, {}
    restricted = None
    disruptions = 0
    unavailable = set()
    counts = Counter()
    flows = defaultdict(Counter)
    derived = generated = measurement = None
    dm = info["backend"] == "netsquid"
    atom_time = {}
    events = 0
    gates, generators = {}, {}

    def fidelity(pair):
        return decay(pair["F"], now - pair["us"], 1000 * c["t2_ms"])

    def close(x, y):
        return math.isclose(x, y, rel_tol=0, abs_tol=1e-8 if dm else 1e-12)

    def pair(uid):
        check(uid in live and live[uid]["flow"] == fid, f"Invalid pair ownership {uid}")
        return live[uid]

    def bind(record, pid, endpoints, delay):
        record.update(ends=endpoints, delay=delay, lane=pid)
        if endpoints == (q.src, q.dst):
            record["lane"] = None
            if pid is None:
                slots.update(endpoints)
            else:
                check(
                    not plans.pop(pid)[3] and held.pop(pid) == Counter(endpoints),
                    "Invalid endpoint handoff",
                )
                del routes[pid]

    for event in records(folder / "events.jsonl"):
        events += 1
        t, kind, fid = event["us"], event["event"], event["flow"]
        check(type(t) is int and t >= now, f"Invalid event time at record {events}")
        if t != now:
            used.clear()
        now = t
        inside = start <= now < start + dt
        if kind in ("FAULT", "RESTORE"):
            check(fid is None and c.get("fault"), "Unexpected disruption")
            onset = start + dt // 2
            if kind == "FAULT":
                check(
                    disruptions == 0 and now == onset and event["resource"] == r["resource"],
                    "Incorrect disruption target or onset",
                )
                if c["fault"] == "edge":
                    unavailable = {e for e in edges if str(e) == event["resource"]}
                    check(unavailable, "Invalid interrupted link")
                else:
                    target = graph.failure_target(c["fault"])
                    check(str(target) == event["resource"], "Inconsistent common fault target")
                    if c["fault"] == "memory":
                        restricted = target
                    else:
                        unavailable.update(target)
            else:
                check(
                    disruptions == 1 and now == onset + c["failure_ms"] * 1000,
                    "Incorrect restoration time",
                )
                restricted = None
                unavailable.clear()
            disruptions += 1
            continue
        check(type(fid) is int and 0 <= fid < len(reqs), "Unexpected flow")
        q = reqs[fid]
        f = flows[fid]
        if kind == "OPEN":
            check(fid not in status and q.at == now, "Unexpected opening")
            status[fid] = "OPEN"
            continue
        if kind in ("ACCEPT", "REJECT"):
            check(status.get(fid) == "OPEN" and now == q.at, "Unexpected admission event")
            status[fid] = "ACTIVE" if kind == "ACCEPT" else "REJECTED"
            continue
        check(status.get(fid) == "ACTIVE", f"Inactive flow {fid}")
        if kind == "BUDGET":
            check(event["need"] > 0 and 0 <= event["probability"] <= 1, "Invalid tail")
            check(event["feasible"] == (event["probability"] >= q.reliability),
                  "Reliability threshold mismatch")
            check(all(0 <= p <= 1 for p in event["pending"]), "Invalid pending yield")
            check(all(type(k) is int and k >= 0 for k in event["attempts"]), "Invalid quota")
        elif kind == "ISSUE":
            op = event["op"]
            check(event["score"] > 0 and math.isfinite(event["score"]), "Invalid action priority")
            if op in ("generate", "retry"):
                owner, begin, expires, links = plans[event["key"]]
                step = round(1e6 / c["link_hz"])
                check(owner == fid and now + step <= expires, "Unleased generation")
                for e in map(tuple, event["edges"]):
                    check(e in links and generators.get(e, 0) <= now, "Generation conflict")
                    generators[e] = now + step
            else:
                check(op in ("swap", "purify"), "Unknown gate")
                nodes = event["nodes"]
                check(len(nodes) == (1 if op == "swap" else 2), "Incorrect gate arity")
                for v in nodes:
                    check(gates.get(v, 0) <= now, "Concurrent gates on a common node")
                    gates[v] = now + c[op + "_us"]
        elif kind == "PLAN":
            pid, nodes = event["plan"], event["nodes"]
            check(
                pid not in seen
                and nodes[0] == q.src
                and nodes[-1] == q.dst
                and len(set(nodes)) == len(nodes),
                "Invalid plan or endpoints",
            )
            links = {tuple(sorted(x)) for x in zip(nodes, nodes[1:])}
            check(
                links <= edges and event["expires"] == min(q.deadline, now + c["lease_us"]),
                "Invalid route or lease",
            )
            plans[pid] = (fid, now, event["expires"], links)
            routes[pid] = nodes
            held[pid] = Counter(v for link in links for v in link)
            slots.update(held[pid])
            for v in held[pid]:
                limit = min(4, c["slots"]) if v == restricted else c["slots"]
                check(slots[v] <= limit, "Memory capacity exceeded")
            seen.add(pid)
            f["attempts"] += 1
            counts["attempts"] += inside
        elif kind == "END-PLAN":
            pid = event["plan"]
            check(plans.pop(pid)[0] == fid, "Plan owner mismatch")
            del routes[pid]
            slots.subtract(held.pop(pid))
        elif kind == "PAIR":
            uid, parents = event["pair"], event["parents"]
            check(uid not in seen and 0.25 - 1e-8 <= event["F"] <= 1, "Invalid pair")
            seen.add(uid)
            if parents:
                check(
                    derived is not None
                    and derived[:3] == (fid, now, parents)
                    and all(x not in live for x in parents)
                    and close(derived[3], event["F"])
                    and derived[4] == event["level"],
                    "Incorrect operation output",
                )
                event["cost"] = derived[5]
                bind(event, *derived[6:])
                derived = None
            else:
                check(generated is None and event["level"] == 0, "Missing generation result")
                generated = (fid, now, uid)
                event["cost"] = 1
            live[uid] = event
        elif kind == "GEN-RESULT":
            owner, begin, expires, links = plans[event["plan"]]
            edge = tuple(event["edge"])
            check(
                owner == fid
                and begin + step <= now <= expires
                and edge in links
                and edge not in used,
                "Invalid generation slot or expired lease",
            )
            used.add(edge)
            counts["link_trials"] += inside
            if event["success"]:
                check(edge not in unavailable, "Successful generation on an unavailable link")
                check(generated == (fid, now, event["pair"]), "Unmatched elementary pair")
                generated = None
                links.remove(edge)
                nodes = routes[event["plan"]]
                ends = next((u, v) for u, v in zip(nodes, nodes[1:]) if {u, v} == set(edge))
                bind(pair(event["pair"]), event["plan"], ends, (len(nodes) - 1) * c["signal_us"])
                counts["elementary"] += inside
            else:
                check(event["pair"] is None, "Failed generation created a pair")
        elif kind in ("BELL-MEASURE", "PARITY-MEASURE"):
            bits = event["bits"]
            check(
                dm and measurement is None and len(bits) == 2 and all(x in (0, 1) for x in bits),
                "Invalid measurement",
            )
            op = "swap" if kind == "BELL-MEASURE" else "purify"
            measurement = (fid, now, op, event["inputs"], op == "swap" or bits[0] == bits[1])
        elif kind == "OP-RESULT":
            a, b = event["inputs"]
            op, ok = event["operation"], event["success"]
            check(
                op in ("swap", "purify") and type(ok) is bool and a != b and derived is None,
                "Invalid operation",
            )
            if dm and (op == "purify" or ok):
                check(measurement == (fid, now, op, [a, b], ok), "Measurement outcome mismatch")
                measurement = None
            x, y = pair(a), pair(b)
            check(x["level"] == y["level"], "Recurrence level mismatch")
            lane = x["lane"]
            ends = (x["ends"][0], y["ends"][1])
            delay = max(x["delay"], y["delay"])
            if op == "swap":
                join = x["ends"][1]
                check(
                    lane is not None
                    and lane == y["lane"]
                    and join == y["ends"][0]
                    and now >= max(x["us"], y["us"]) + c["swap_us"],
                    "Invalid swap inputs",
                )
                if ok:
                    held[lane][join] -= 2
                    slots[join] -= 2
            else:
                check(
                    lane is None
                    and y["lane"] is None
                    and x["ends"] == y["ends"]
                    and now >= max(x["us"], y["us"]) + c["purify_us"] + delay,
                    "Invalid recurrence inputs",
                )
            for uid in (a, b):
                check(uid not in release and uid not in handoffs, "Pair used twice")
                release[uid] = (now, op if ok else op + "_fail")
            counts["swaps"] += inside and op == "swap"
            if ok:
                if op == "swap":
                    value, level = swap(fidelity(x), fidelity(y)), 0
                else:
                    value, level = purify(fidelity(x), fidelity(y))[1], x["level"] + 1
                    counts["purified"] += inside
                derived = (fid, now, [a, b], value, level, x["cost"] + y["cost"], lane, ends, delay)
        elif kind == "PAIR-READY":
            uid = event["pair"]
            check(
                uid not in handoffs
                and uid not in release
                and pair(uid)["lane"] is None
                and now >= live[uid]["us"] + live[uid]["delay"]
                and close(event["F"], fidelity(pair(uid))),
                "Invalid delivery or storage fidelity",
            )
            ok = event["F"] >= q.fmin and now <= q.deadline
            check(event["qualified"] is ok, "Incorrect delivery qualification")
            if q.mode == "atomic":
                check(ok and atom_time.setdefault(fid, now) == now, "Partial atomic delivery")
            f["raw"] += 1
            counts["raw"] += inside
            if ok:
                f["qualified"] += 1
                counts["qualified"] += inside
                counts[q.tenant] += inside
            handoffs[uid] = (fid, now)
            release[uid] = (now, "qualified" if ok else "fidelity")
        elif kind == "RELEASE":
            uid, why = event["pair"], event["reason"]
            cost = pair(uid)["cost"]
            if live[uid]["lane"] is None:
                slots.subtract(live[uid]["ends"])
            del live[uid]
            if uid in release:
                check(release.pop(uid) == (now, why), "Incorrect release reason or time")
            else:
                check(
                    why in ("expired", "outage", "cancel", "retry", "fidelity", "swap_fail"),
                    "Release without corresponding action",
                )
            if inside:
                if why == "qualified":
                    counts["useful_inputs"] += cost
                elif why not in ("swap", "purify"):
                    counts["wasted"] += cost
                    counts["lost_" + why] += cost
        elif kind == "CONSUMED":
            uid = event["pair"]
            check(
                uid not in live and handoffs.pop(uid, None) == (fid, now), "Unmatched consumption"
            )
        elif kind in ("COMPLETE", "CANCEL", "FAIL"):
            state = event["status"]
            expected = {
                "COMPLETE": "COMPLETE",
                "CANCELLED": "CANCEL",
                "FIDELITY": "FAIL",
                "CONFIDENCE-LOST": "FAIL",
                "DEADLINE": "FAIL",
            }
            check(
                expected.get(state) == kind
                and f["qualified"] == event["qualified"]
                and (state == "COMPLETE") == (f["qualified"] == q.n)
                and (state != "DEADLINE" or now == q.deadline + 1),
                "Incorrect terminal status",
            )
            check(q.mode != "atomic" or f["qualified"] in (0, q.n), "Incomplete atomic delivery")
            status[fid] = state
        else:
            check(kind == "REPLAN", f"Unknown event {kind}")
    check(
        not live
        and not plans
        and not any(slots.values())
        and not release
        and not handoffs
        and not derived
        and not generated
        and not measurement,
        "Unfinished pair lifecycle",
    )
    check(disruptions == (2 if c.get("fault") else 0), "Incomplete disruption record")
    check(len(status) == len(reqs), "Missing requests")
    seen_flows = set()
    cohort = Counter()
    for record in records(folder / "flows.jsonl"):
        fid = record["flow"]
        check(
            fid in status and fid not in seen_flows and status[fid] not in ("OPEN", "ACTIVE"),
            "Duplicate or incomplete flow",
        )
        seen_flows.add(fid)
        q = reqs[fid]
        check(
            asdict(q) == record["request"]
            and record["status"] == status[fid]
            and all(record[k] == flows[fid][k] for k in ("qualified", "raw", "attempts")),
            "Flow summary mismatch",
        )
        if start <= q.at < start + dt:
            cohort[status[fid]] += 1
    check(len(seen_flows) == len(reqs), "Missing flow summary")
    check(
        sum(cohort.values()) == r["requests"] == r["admitted"] + r["rejected"],
        "Inconsistent cohort",
    )
    for state, k in (
        ("COMPLETE", "completed"),
        ("REJECTED", "rejected"),
        ("CANCELLED", "cancelled"),
        ("DEADLINE", "deadline"),
        ("CONFIDENCE-LOST", "confidence_lost"),
        ("FIDELITY", "fidelity"),
    ):
        check(cohort[state] == r[k], f"Incorrect {k} count")
    keys = (
        "attempts qualified raw link_trials elementary swaps purified useful_inputs wasted".split()
    )
    for k in keys + [k for k in r if k.startswith("lost_")]:
        check(counts[k] == r[k], f"Trace count mismatch for {k}")
    for k, counter in (
        ("goodput", "qualified"),
        ("raw_rate", "raw"),
        *((f"tenant_{x}", x) for x in "ABC"),
    ):
        check(equal(r[k], counts[counter] * 1e6 / dt), f"Rate mismatch for {k}")
    return dict(events=events, requests=len(reqs), qualified=counts["qualified"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.folder), indent=2))
    except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        parser.error(str(exc))
