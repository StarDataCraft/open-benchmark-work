"""Check direct pack orders by independent, chronological replay of every demand path.

Faithful local transcription of the official FrontierOR checker (CC BY 4.0), read from
the challenge site, so the solver can be validated offline against the exact semantics.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}.")
        result[key] = value
    return result


def _validate_shape(d, answer):
    if type(answer) is not dict or set(answer) != {"regular", "express", "objective_value"}:
        raise ValueError("Expected exactly regular, express and objective_value.")
    n = len(d["items"])
    count = (1 << d["days"]) - 1
    for kind in ("regular", "express"):
        matrix = answer[kind]
        if type(matrix) is not list or len(matrix) != count:
            raise ValueError(f"{kind} must contain exactly {count} rows.")
        for node, row in enumerate(matrix):
            if type(row) is not list or len(row) != n:
                raise ValueError(f"{kind}[{node}] must contain exactly {n} quantities.")
            if any(type(q) is not int or q < 0 for q in row):
                raise ValueError(f"{kind}[{node}] must contain nonnegative integer pack counts.")


def _order_costs(d, answer):
    """Price the two independent modes and check constraints local to a decision."""
    priced = []
    for node, (regular, express) in enumerate(zip(answer["regular"], answer["express"])):
        day = (node + 1).bit_length() - 1
        regular_volume = express_volume = 0
        ordinary = urgent = 0
        supplier_packs = Counter()
        for j, item in enumerate(d["items"]):
            q, e = regular[j], express[j]
            pack_volume = item["pack"] * item["volume"]
            if q:
                if day + item["lead"] >= d["days"]:
                    raise ValueError(f"Node {node}, item {j} arrives beyond the horizon.")
                if q < item["minimum"]:
                    raise ValueError(f"Node {node}, item {j} is below the regular minimum.")
                regular_volume += q * pack_volume
                ordinary += q * item["regular"]
                supplier_packs[item["supplier"]] += q
            if e:
                express_volume += e * pack_volume
                urgent += e * item["express"]
        if regular_volume > d["regular_capacity"][day]:
            raise ValueError(f"Node {node} exceeds regular order volume.")
        if express_volume > d["express_capacity"][day]:
            raise ValueError(f"Node {node} exceeds express order volume.")
        for s, packs in supplier_packs.items():
            supplier = d["suppliers"][s]
            ordinary += supplier["fee"]
            if packs >= supplier["threshold"]:
                ordinary -= packs * supplier["rebate"]
        uses_express = any(express)
        if uses_express:
            urgent += d["express_fee"]
        priced.append((ordinary, urgent, uses_express))
    return priced


def _path(d, answer, priced, path_id):
    """Use absolute last selling days. Ordinary orders consume space only on receipt."""
    items = d["items"]
    lots = [Counter({i: q for i, q in enumerate(p["initial"]) if q}) for p in items]
    receipts = [Counter() for _ in range(d["days"])]
    node = 0
    regular = express = lost = hold = expire = express_days = 0
    for day in range(d["days"]):
        c_regular, c_express, used = priced[node]
        regular += c_regular
        express += c_express
        express_days += int(used)
        if express_days > d["express_days"]:
            raise ValueError(f"Path {path_id}, node {node} exceeds the express-day limit.")
        occupied = 0
        for j, item in enumerate(items):
            q = answer["regular"][node][j]
            if q:
                receipts[day + item["lead"]][j] += q * item["pack"]
            fresh = receipts[day][j] + answer["express"][node][j] * item["pack"]
            if fresh:
                end = day + len(item["initial"]) - 1
                lots[j][end] += fresh
            occupied += item["volume"] * sum(lots[j].values())
        if occupied > d["cold_capacity"]:
            raise ValueError(
                f"Path {path_id}, node {node} uses {occupied} cold volume before sales "
                f"but capacity is {d['cold_capacity']}."
            )
        bit = (path_id >> (d["days"] - 1 - day)) & 1
        edge = 2 * node + bit
        for j, requested in enumerate(d["demand"][edge]):
            inventory = lots[j]
            for end in sorted(inventory):
                if requested == 0:
                    break
                take = min(requested, inventory[end])
                requested -= take
                inventory[end] -= take
                if not inventory[end]:
                    del inventory[end]
            lost += requested * items[j]["lost"]
            expire += inventory.pop(day, 0) * items[j]["expire"]
            hold += sum(inventory.values()) * items[j]["hold"]
        node = edge + 1
    expire += sum(sum(inv.values()) * item["expire"] for inv, item in zip(lots, items))
    return regular, express, lost, hold, expire


def replay(d, answer):
    """Return the exact integer sum over leaves, including shared-prefix costs per leaf."""
    _validate_shape(d, answer)
    priced = _order_costs(d, answer)
    return sum(sum(_path(d, answer, priced, path)) for path in range(1 << d["days"]))


def _result():
    return dict(feasible=False, reported_objective_value=None, computed_objective_value=None,
                violations=[], violated_constraints=[], violation_magnitudes=[])


def check(d, answer):
    result = _result()
    try:
        if type(answer) is not dict or type(answer.get("objective_value")) is not int:
            raise ValueError("objective_value must be an integer.")
        result["reported_objective_value"] = answer["objective_value"]
        cost = replay(d, answer)
        result["computed_objective_value"] = cost
        if answer["objective_value"] != cost:
            raise ValueError(f"Reported objective_value must equal the replayed cost {cost}.")
        result["feasible"] = True
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        result["violations"].append(str(exc))
        result["violated_constraints"].append("solution_contract_or_replay")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("instance_path", "solution_path", "result_path"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.instance_path.read_bytes())
    try:
        answer = json.loads(args.solution_path.read_bytes(), object_pairs_hook=_unique_keys)
        result = check(data, answer)
    except (ValueError, RecursionError) as exc:
        result = _result()
        result["violations"].append(str(exc))
        result["violated_constraints"].append("invalid_json")
    args.result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
