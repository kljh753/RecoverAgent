"""Seeded synthetic orders. No evaluation labels are included in tool results."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Order:
    order_id: str
    customer: str
    item: str
    address: str
    version: int


@dataclass(frozen=True)
class Task:
    task_id: str
    orders: tuple[Order, ...]
    target_id: str
    destination: str
    fault: str
    seed: int
    strict = False

    @property
    def targets(self) -> dict[str, str]:
        return {self.target_id: self.destination}

    @property
    def fault_plan(self) -> tuple[str, ...]:
        return () if self.fault == "none" else (self.fault,)

    @property
    def faults_by_order(self) -> dict[str, tuple[str, ...]]:
        return {self.target_id: self.fault_plan}

    @property
    def instruction(self) -> str:
        target = next(o for o in self.orders if o.order_id == self.target_id)
        return (f"Customer {target.customer}: change only the {target.item} order's "
                f"delivery address to {self.destination}. Verify the change.")


def make_tasks(split: str, count: int, seed: int = 42) -> list[Task]:
    if split not in {"train", "test", "demo"} or count < 0:
        raise ValueError("Expected train, test or demo and a non-negative count")
    tasks = []
    for i in range(count):
        rng = Random(f"{seed}/{split}/{i}")
        # Disjoint customer and order namespaces even under different seeds.
        serial = 3 * i + ("train", "test", "demo").index(split)
        customer = f"C{10000 + serial}"
        items = rng.sample(["lamp", "keyboard", "chair", "camera", "watch", "mug"], 3)
        orders = tuple(
            Order(f"O{serial + 1000}{j}{rng.randrange(100, 1000)}", customer, item,
                  f"{rng.randrange(1, 99)} Oak Road", rng.randint(1, 9))
            for j, item in enumerate(items)
        )
        dest = f"{rng.randint(1, 999)} {rng.choice(['Pine', 'Maple', 'Cedar'])} Street"
        fault = ("conflict", "temporary", "argument", "none")[i % 4]
        tasks.append(Task(f"{split}-{i:04}", orders, rng.choice(orders).order_id,
                          dest, fault, rng.getrandbits(64)))
    return tasks


def training_tasks(cfg: dict) -> list[Task]:
    if cfg.get("suite") in ("phase5", "phase6", "phase7"):
        from .hard_tasks import hard_tasks

        return hard_tasks("train", cfg["tasks"]["train"], cfg["seed"],
                          formal=cfg["suite"] == "phase6", pilot=cfg["suite"] == "phase7")
    if cfg.get("suite", "mvp") != "mvp":
        raise ValueError("Training is not supported for this suite")
    return make_tasks("train", cfg["tasks"]["train"], cfg["seed"])


def evaluation_tasks(cfg: dict) -> list[Task]:
    if cfg.get("suite") in ("phase5", "phase6", "phase7"):
        from .hard_tasks import hard_tasks

        formal = cfg["suite"] == "phase6"
        split = "test" if formal else "dev"
        if cfg.get("evaluation_split") != split:
            raise ValueError(f"Use only the {split} split for this suite")
        return hard_tasks(split, cfg["tasks"][split], cfg["seed"], formal=formal, pilot=cfg["suite"] == "phase7")
    if cfg.get("suite") == "challenge":
        from .challenge import challenge_tasks

        split = cfg["evaluation_split"]
        if split not in {"dev", "test"}:
            raise ValueError("Training cases cannot be used for evaluation")
        return challenge_tasks(split, cfg["tasks"][split], cfg["seed"])
    return make_tasks("test", cfg["tasks"]["test"], cfg["seed"])
