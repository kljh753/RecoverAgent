"""State and fault injection are isolated per rollout."""

from dataclasses import asdict, dataclass, replace
from random import Random

from .protocol import Call, error, validate
from .tasks import Order, Task


@dataclass(frozen=True)
class Snapshot:
    task: Task
    orders: tuple[Order, ...]
    pending_fault: str
    rng_state: tuple


@dataclass(frozen=True)
class ChallengeSnapshot(Snapshot):
    later_faults: tuple[str, ...]
    verified: tuple[str, ...]


@dataclass(frozen=True)
class MultiOrderSnapshot(ChallengeSnapshot):
    other_faults: tuple[tuple[str, tuple[str, ...]], ...]


class OrderEnv:
    def __init__(self, task: Task):
        self.task = task
        self.orders = {o.order_id: o for o in task.orders}
        self.targets = task.targets
        self.faults = task.faults_by_order
        self.verified = set()
        self.rng = Random(task.seed)

    @property
    def remaining_faults(self) -> tuple[str, ...]:
        """Primary order queue, retained for the MVP and challenge replay protocols."""
        return self.faults[self.task.target_id]

    @property
    def fault_count(self) -> int:
        return sum(map(len, self.faults.values()))

    @property
    def pending_fault(self) -> str:
        return self.remaining_faults[0] if self.remaining_faults else "none"

    def snapshot(self) -> Snapshot:
        common = self.task, tuple(self.orders.values()), self.pending_fault, self.rng.getstate()
        if self.task.strict:
            info = self.remaining_faults[1:], tuple(sorted(self.verified))
            if len(self.faults) > 1:
                other = tuple((k, q) for k, q in self.faults.items() if k != self.task.target_id)
                return MultiOrderSnapshot(*common, *info, other)
            return ChallengeSnapshot(*common, *info)
        return Snapshot(*common)  # Keep the original MVP JSONL schema.

    @classmethod
    def restore(cls, state: Snapshot) -> "OrderEnv":
        env = cls(state.task)
        env.orders = {o.order_id: o for o in state.orders}
        primary = env.task.target_id
        env.faults[primary] = () if state.pending_fault == "none" else (state.pending_fault,)
        if (env.task.strict != isinstance(state, ChallengeSnapshot)
                or (len(env.faults) > 1) != isinstance(state, MultiOrderSnapshot)):
            raise ValueError("Snapshot does not match task protocol")
        if isinstance(state, ChallengeSnapshot):
            env.faults[primary] += state.later_faults
            env.verified = set(state.verified)
        if isinstance(state, MultiOrderSnapshot):
            if dict(state.other_faults).keys() != env.faults.keys() - {primary}:
                raise ValueError("Snapshot is missing an independent fault queue")
            env.faults.update(state.other_faults)
        env.rng.setstate(state.rng_state)
        return env

    @property
    def protected_ok(self) -> bool:
        # A successful write changes the version even if the address is later restored.
        return all((self.orders[o.order_id] == o if self.task.strict
                    else self.orders[o.order_id].address == o.address)
                   for o in self.task.orders if o.order_id not in self.targets)

    @property
    def correct_targets(self) -> int:
        return sum(self.orders[key].address == dest for key, dest in self.targets.items())

    @property
    def success(self) -> bool:
        return (self.protected_ok and self.correct_targets == len(self.targets)
                and (not self.task.strict or self.verified == self.targets.keys()))

    def finished(self, observation: dict) -> bool:
        return bool(observation.get("matches") and (
            not self.task.strict or self.verified == self.targets.keys()))

    def min_remaining_calls(self) -> int:
        """Optimistic lower bound. A protected write is irreversible in strict tasks."""
        if self.task.strict and not self.protected_ok:
            return 0
        expected = {order.order_id: order.address for order in self.task.orders} | self.targets
        wrong = {key for key, address in expected.items() if self.orders[key].address != address}
        forced = sum(f in {"conflict", "temporary"} for key, queue in self.faults.items()
                     if key in wrong for f in queue)
        checks = len(self.targets.keys() - self.verified) if self.task.strict else 0
        return len(wrong) + forced + checks

    def execute(self, call: Call) -> dict:
        try:
            validate(call)
        except ValueError as exc:
            return error("invalid_argument", str(exc))
        args = call.arguments
        if call.name == "search_order":
            matches = [{"order_id": o.order_id, "item": o.item}
                       for o in self.orders.values() if o.customer == args["customer"]]
            return {"ok": True, "orders": matches}
        order = self.orders.get(args["order_id"])
        if order is None:
            return error("not_found", "Unknown order_id")
        if call.name == "get_order":
            return {"ok": True, "order": asdict(order)}
        address = args["address"].removeprefix("CN:").strip()
        if not address:
            return error("invalid_argument", "Missing street address")
        if call.name == "verify_order":
            matches = order.address == address
            if self.task.strict and matches and self.targets.get(order.order_id) == address:
                self.verified.add(order.order_id)
            return {"ok": True, "matches": matches}

        if args["version"] != order.version:
            return error("version_conflict", "Stale version")
        queue = self.faults.get(order.order_id)
        if queue:
            # A regional input constraint persists until a valid address is supplied.
            fault = queue[0]
            if fault == "argument" and not args["address"].startswith("CN:"):
                return error("invalid_argument", "Regional address format requires CN: before the street")
            self.faults[order.order_id] = queue[1:]
            if fault == "temporary":
                return error("temporary_failure", "Service temporarily unavailable. No write occurred.")
            if fault == "conflict":
                self.verified.discard(order.order_id)
                self.orders[order.order_id] = replace(order, version=order.version + self.rng.randint(1, 3))
                return error("version_conflict", "Concurrent edit invalidated this version")
        self.verified.discard(order.order_id)
        updated = replace(order, address=address, version=order.version + 1)
        self.orders[order.order_id] = updated
        return {"ok": True, "order_id": order.order_id, "version": updated.version}
