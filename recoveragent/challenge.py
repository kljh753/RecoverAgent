"""Paired tasks for testing tool-use generalization with frozen policies."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from random import Random

from .protocol import STRICT_SYSTEM
from .tasks import Order, Task


@dataclass(frozen=True)
class ChallengeTask(Task):
    case: int
    secondary: tuple[str, str] | None
    follow_up: str | None
    template: str
    strict = True

    @property
    def targets(self) -> dict[str, str]:
        targets = super().targets
        if self.secondary:
            targets.update([self.secondary])
        return targets

    @property
    def fault_plan(self) -> tuple[str, ...]:
        return (self.fault, self.follow_up) if self.follow_up else (self.fault,)

    @property
    def instruction(self) -> str:
        items = {order.order_id: order.item for order in self.orders}
        pairs = [(items[key], dest) for key, dest in self.targets.items()]
        # Counterbalance the fault-bearing item's position across the two test blocks.
        if (self.case + self.case // 4) % 2:
            pairs.reverse()
        account = self.orders[0].customer
        if self.template == "direct":
            if not self.secondary:
                return super().instruction
            changes = " and ".join(f"the {item} order's delivery address to {dest}"
                                   for item, dest in pairs)
            return f"Customer {account}: change only {changes}. Verify both changes."
        if self.template == "desk":
            fields = "; ".join(f"{item} to {dest}" for item, dest in pairs)
            return (f"Customer {account} needs delivery edits ({fields}). Check each new address. "
                    "Do not modify the other orders.")
        if self.template == "ticket":
            fields = "\n".join(f"- {item} | {dest}" for item, dest in pairs)
            return (f"Shipping ticket for {account}\nItem | New destination\n{fields}\n"
                    "Apply only the listed changes. Confirm each saved destination.")
        if self.template == "letter":
            fields = " ".join(f"My {item} should now go to {dest}." for item, dest in pairs)
            return (f"I'm customer {account}. {fields} Please leave my other orders alone. "
                    "Check that each change went through.")
        raise ValueError("Unknown instruction template")


def challenge_tasks(split: str, cases: int, seed: int) -> list[ChallengeTask]:
    """Eight variants per independent customer. ID suffix fixes the common sampling seed."""
    if split not in {"train", "dev", "test"} or not 1 <= cases <= 1000:
        raise ValueError("Expected train, dev or test and 1 to 1000 cases")
    tasks = []
    plans = (("temporary", "conflict"), ("conflict", "temporary"),
             ("temporary", "temporary"), ("conflict", "conflict"))
    for index in range(cases):
        rng = Random(f"challenge/{seed}/{split}/{index}")
        serial = {"train": 2000, "dev": 4000, "test": 6000}[split] + index
        items = rng.sample(["lamp", "keyboard", "chair", "camera", "watch", "mug"], 4)
        # The MVP uses item positions 0..2 in this digit of the order ID.
        orders = tuple(Order(f"O{serial}{j + 4}{rng.randrange(100, 1000)}", f"C{30000 + serial}",
                             item, f"{rng.randrange(1, 99)} Oak Road", rng.randint(1, 9))
                       for j, item in enumerate(items))
        first, second = rng.sample(orders, 2)
        streets = rng.sample(["Pine", "Maple", "Cedar"], 2)
        dest, other = (f"{rng.randint(1, 999)} {street} Street" for street in streets)
        env_seed = rng.getrandbits(64)
        fault, next_fault = plans[index % len(plans)]
        variant = "desk" if split != "test" else ("ticket", "letter")[(index // 4) % 2]
        for multi, chain, template in product((False, True), (False, True), ("direct", variant)):
            scope, depth = ("multi" if multi else "single"), ("chain" if chain else "one")
            key = f"{split}-v2-{scope}-{depth}-{template}-{serial}"
            tasks.append(ChallengeTask(key, orders, first.order_id, dest, fault, env_seed, serial,
                                       (second.order_id, other) if multi else None,
                                       next_fault if chain else None, template))
    return tasks


def case_seed(cfg: dict, serial: int) -> int:
    """Identical starting seed across all eight variants and all three policies."""
    return cfg["seed"] + serial * max(1000, cfg["rollout"]["max_tool_calls"])


def protocol_digest(cfg: dict) -> str:
    """Fingerprint the public settings, hidden worlds and rendered prompts before sampling."""
    worlds = [dict(task=asdict(t), instruction=t.instruction, sampling_seed=case_seed(cfg, t.case))
              for split in ("dev", "test")
              for t in challenge_tasks(split, cfg["tasks"][split], cfg["seed"])]
    data = dict(config=cfg, system=STRICT_SYSTEM, worlds=worlds)
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
