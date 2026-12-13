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


class OrderEnv:
    def __init__(self, task: Task):
        self.task = task
        self.orders = {o.order_id: o for o in task.orders}
        self.pending_fault = task.fault
        self.rng = Random(task.seed)

    def snapshot(self) -> Snapshot:
        return Snapshot(self.task, tuple(self.orders.values()), self.pending_fault,
                        self.rng.getstate())

    @classmethod
    def restore(cls, state: Snapshot) -> "OrderEnv":
        env = cls(state.task)
        env.orders = {o.order_id: o for o in state.orders}
        env.pending_fault = state.pending_fault
        env.rng.setstate(state.rng_state)
        return env

    @property
    def success(self) -> bool:
        return all(
            self.orders[initial.order_id].address == (
                self.task.destination if initial.order_id == self.task.target_id
                else initial.address
            )
            for initial in self.task.orders
        )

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
            return {"ok": True, "matches": order.address == address}

        if args["version"] != order.version:
            return error("version_conflict", "Stale version")
        if order.order_id == self.task.target_id:
            # A regional input constraint persists until a valid address is supplied.
            if self.pending_fault == "argument" and not args["address"].startswith("CN:"):
                return error("invalid_argument", "Regional address format requires CN: before the street")
            fault, self.pending_fault = self.pending_fault, "none"
            if fault == "temporary":
                return error("temporary_failure", "Service temporarily unavailable. No write occurred.")
            if fault == "conflict":
                self.orders[order.order_id] = replace(order, version=order.version + self.rng.randint(1, 3))
                return error("version_conflict", "Concurrent edit invalidated this version")
        updated = replace(order, address=address, version=order.version + 1)
        self.orders[order.order_id] = updated
        return {"ok": True, "order_id": order.order_id, "version": updated.version}
