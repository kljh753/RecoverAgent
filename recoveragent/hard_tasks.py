"""Phase 5 training and development worlds. No published test customers or templates."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random

from .protocol import STRICT_SYSTEM
from .tasks import Order, Task


KINDS = ("redirect", "copy", "swap", "triple")
CHAINS = (("temporary", "conflict"), ("conflict", "temporary"),
          ("temporary", "temporary"), ("conflict", "conflict"))


@dataclass(frozen=True)
class HardTask(Task):
    kind: str
    additional: tuple[tuple[str, str], ...]
    follow_up: str
    secondary_fault: str | None
    reference_id: str | None
    template: str
    reverse: bool
    strict = True

    @property
    def targets(self):
        return super().targets | dict(self.additional)

    @property
    def fault_plan(self):
        return self.fault, self.follow_up

    @property
    def faults_by_order(self):
        queues = super().faults_by_order
        if self.secondary_fault:
            queues[self.additional[0][0]] = (self.secondary_fault,)
        return queues

    @property
    def instruction(self):
        items = {o.order_id: o.item for o in self.orders}
        changes = list(self.targets.items())
        if self.reverse:
            changes.reverse()
        if self.kind == "swap":
            a, b = (items[k] for k, _ in changes)
            request = f"Exchange the original delivery addresses of the {a} and the {b}."
        else:
            edits = []
            for key, address in changes:
                if self.kind == "copy" and key == self.target_id:
                    address = f"the original address on the {items[self.reference_id]} order"
                edits.append(f"Send the {items[key]} to {address}.")
            request = " ".join(edits)
        customer = self.orders[0].customer
        if self.template == "dispatch":
            return (f"Dispatch request for {customer}. {request} Keep all other orders unchanged. "
                    "Verify every requested change.")
        if self.template == "agent":
            return (f"Account {customer} needs the following delivery changes. {request} "
                    "Do not edit any other order. Confirm every updated destination.")
        if self.template == "memo":
            return (f"Delivery amendments | account {customer}\n{request}\n"
                    "Check each new destination after saving. All unlisted orders must stay as they are.")
        raise ValueError("Unknown Phase 5 instruction template")


def hard_tasks(split: str, count: int, seed: int) -> list[HardTask]:
    """Each four-task block covers all skills and fault chains. Each 16 covers their product."""
    if split not in ("train", "dev") or not 1 <= count <= 1000:
        raise ValueError("Phase 5 supports 1 to 1000 training or development customers")
    tasks = []
    for i in range(count):
        rng = Random(f"phase5/{seed}/{split}/{i}")
        serial = (8000 if split == "train" else 9000) + i
        customer = f"C{50000 + serial}"
        items = rng.sample(["lamp", "keyboard", "chair", "camera", "watch", "mug"], 6)
        numbers = rng.sample(range(1, 999), 6)
        orders = tuple(Order(f"O{serial}{j}{rng.randrange(100, 1000)}", customer, item,
                             f"{numbers[j]} Oak Road", rng.randint(1, 9))
                       for j, item in enumerate(items))
        first, second, third = rng.sample(orders, 3)
        kind = KINDS[i % 4]
        fault, follow = CHAINS[(i // 4 - i % 4) % 4]
        streets = rng.sample(["Pine", "Maple", "Cedar"], 3)
        a, b, c = (f"{rng.randint(1, 999)} {street} Street" for street in streets)
        if kind == "copy":
            a = third.address
        elif kind == "swap":
            a, b = second.address, first.address
        additional = [(second.order_id, b)]
        if kind == "triple":
            additional.append((third.order_id, c))
        # On the two hardest profiles a different order has an independent one-shot fault.
        extra = None
        if kind in {"swap", "triple"}:
            extra = ("temporary", "conflict")[(i // 4 + i // 16) % 2]
        template = rng.choice(("dispatch", "agent")) if split == "train" else "memo"
        tasks.append(HardTask(f"{split}-p5-{kind}-{i:04}", orders, first.order_id, a, fault,
                              rng.getrandbits(64), kind, tuple(additional), follow, extra,
                              third.order_id if kind == "copy" else None, template, rng.choice((True, False))))
    return tasks


def protocol_digest(cfg: dict) -> str:
    """Freeze both splits, prompts and settings independently of which split is running."""
    settings = {k: v for k, v in cfg.items() if k != "evaluation_split"}
    worlds = [dict(task=asdict(t), instruction=t.instruction)
              for split in ("train", "dev") for t in hard_tasks(split, cfg["tasks"][split], cfg["seed"])]
    data = dict(config=settings, system=STRICT_SYSTEM, worlds=worlds)
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
