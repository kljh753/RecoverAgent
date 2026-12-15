"""Strict multi-order worlds with independent customers and held-out instruction styles."""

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
            if self.template == "manifest":
                request = f"- {a} and {b} | swap their original addresses"
            elif self.template == "email":
                request = (f"The {a} should go to the old address of the {b}, "
                           f"and the {b} to the old address of the {a}.")
        else:
            edits = []
            for key, address in changes:
                if self.kind == "copy" and key == self.target_id:
                    address = f"the original address on the {items[self.reference_id]} order"
                if self.template == "manifest":
                    edits.append(f"- {items[key]} | {address}")
                elif self.template == "email":
                    edits.append(f"Please deliver my {items[key]} to {address}.")
                else:
                    edits.append(f"Send the {items[key]} to {address}.")
            request = ("\n" if self.template == "manifest" else " ").join(edits)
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
        if self.template == "manifest":
            return (f"Delivery change list for {customer}\nItem | New destination\n{request}\n"
                    "Edit only the listed items. Verify every change after saving.")
        if self.template == "email":
            return (f"I'm writing about account {customer}. {request} Please leave everything else "
                    "untouched and check each updated shipping address.")
        raise ValueError("Unknown instruction template")


def hard_tasks(split: str, count: int, seed: int, *, formal=False, pilot=False) -> list[HardTask]:
    """The semantic pilot reserves half of its development cases for cross-order copies."""
    if pilot and (formal or count > 500):
        raise ValueError("Phase 7 is a separate train/dev pilot with at most 500 customers per split")
    phase = 7 if pilot else 6 if formal else 5
    if split not in ("train", "test" if formal else "dev") or not 1 <= count <= 1000:
        raise ValueError(f"Invalid split or customer count for Phase {phase}")
    if formal or pilot:
        # Customer labels do not encode the skill or fault pair.
        serials = Random(f"phase{phase}/{seed}/{split}/ids").sample(range(500 if pilot else 1000), count)
    tasks = []
    for i in range(count):
        rng = Random(f"phase{phase}/{seed}/{split}/{i}")
        serial = (8000 if split == "train" else 9000) + i
        if formal:
            serial = (3000 if split == "train" else 5000) + serials[i]
        if pilot:
            serial = (7000 if split == "train" else 7500) + serials[i]
        customer = f"C{(70000 if formal or pilot else 50000) + serial}"
        items = rng.sample(["lamp", "keyboard", "chair", "camera", "watch", "mug"], 6)
        numbers = rng.sample(range(1, 999), 6)
        orders = tuple(Order(f"O{serial}{j}{rng.randrange(100, 1000)}", customer, item,
                             f"{numbers[j]} Oak Road", rng.randint(1, 9))
                       for j, item in enumerate(items))
        first, second, third = rng.sample(orders, 3)
        block, slot = divmod(i, 4)
        kind = ("copy", "swap", "triple", "copy")[slot] if pilot else KINDS[slot]
        chain = (block - slot) % 4
        fault, follow = CHAINS[chain]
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
        env_seed, reverse = rng.getrandbits(64), rng.choice((True, False))
        if formal:
            # Across each 64 customers, two independent replicas per skill × chain × style.
            template = (("dispatch", "agent")[(i // 16 + i) % 2] if split == "train"
                        else ("manifest", "email")[(i // 16) % 2])
            reverse = bool((i // 32 + i // 4 + i) % 2)
            if extra:
                extra = ("temporary", "conflict")[(i // 32 + i // 16 + i) % 2]
        if pilot:
            styles = ("dispatch", "agent") if split == "train" else ("manifest", "email")
            template = styles[(block // 4 + chain) % 2]
            reverse = bool((block // 4 + chain // 2 + (slot == 3)) % 2)
            if extra:
                extra = ("temporary", "conflict")[(block // 4 + slot + (chain in (1, 2))) % 2]
        tasks.append(HardTask(f"{split}-p{phase}-{kind}-{i:04}", orders, first.order_id, a, fault,
                              env_seed, kind, tuple(additional), follow, extra,
                              third.order_id if kind == "copy" else None, template, reverse))
    return tasks


def protocol_digest(cfg: dict) -> str:
    """Freeze both splits, prompts and settings independently of which split is running."""
    formal = cfg.get("suite") == "phase6"
    pilot = cfg.get("suite") == "phase7"
    settings = {k: v for k, v in cfg.items() if k not in ("evaluation_split", "protocol_digest")}
    if formal or pilot:
        from .schedule import ARMS, PILOT_ARMS, training_batches

        settings["arms"] = PILOT_ARMS if pilot else ARMS
        overrides = set().union(*settings["arms"].values())
        settings["training"] = {k: v for k, v in cfg["training"].items() if k not in overrides}
        settings["batches"] = [[t.task_id for t in block] for _, block in training_batches(cfg)]
    worlds = [dict(task=asdict(t), instruction=t.instruction)
              for split in ("train", "test" if formal else "dev")
              for t in hard_tasks(split, cfg["tasks"][split], cfg["seed"], formal=formal, pilot=pilot)]
    data = dict(config=settings, system=STRICT_SYSTEM, worlds=worlds)
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
