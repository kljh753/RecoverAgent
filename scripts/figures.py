"""Draw README figures using only Python and the published synthetic experiment records."""

import argparse
import json
from html import escape
from pathlib import Path

from recoveragent.environment import OrderEnv
from recoveragent.hard_tasks import KINDS
from recoveragent.recovery import SEMANTIC_ERRORS
from recoveragent.rollout import execute_action
from recoveragent.tasks import evaluation_tasks, make_tasks, training_tasks
from scripts.challenge import FACTORS, factors, replay_split
from scripts.phase5 import development_results
from scripts.phase6 import test_results
from scripts.phase7 import read as pilot_rows, summarize as pilot_summary


ROOT = Path(__file__).resolve().parents[1]
MVP = ROOT / "reports/mvp"
CHALLENGE = ROOT / "reports/challenge"
PHASE5 = ROOT / "reports/phase5"
PHASE6 = ROOT / "reports/phase6"
PHASE7 = ROOT / "reports/phase7"
OUT = ROOT / "assets/figures"

INK, MUTED, RULE = "#162C46", "#50657C", "#D7E1EB"
BLUE, PALE = "#3167A3", "#F2F7FD"
VIOLET, LILAC, WASH = "#7052B3", "#EAE3FA", "#F8F6FE"
TEAL, MINT = "#087966", "#E1F5EF"
RUST, APRICOT = "#B34B1D", "#FDEADB"
GRAY, WHITE = "#E7ECF2", "#FFFFFF"


class Figure:
    """A fixed paper background also works when GitHub switches themes."""

    def __init__(self, height, title, description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}"'
            f' viewBox="0 0 1280 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<g font-family="Arial, Helvetica, sans-serif" stroke-linejoin="round" stroke-linecap="round">',
        ]
        self.rect(1, 1, 1278, height - 2, WHITE, RULE, 18, 2)

    def rect(self, x, y, w, h, fill, stroke="none", radius=0, width=1.6, dash=""):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}"'
                          f' fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dashed}/>')

    def path(self, d, stroke, width=2, fill="none", dash=""):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dashed}/>')

    def dot(self, x, y, r, fill, stroke="none", width=2):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"'
                          f' stroke="{stroke}" stroke-width="{width}"/>')

    def text(self, x, y, s, size=20, color=INK, bold=False, align="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}"'
                          f' font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(str(s))}</text>')

    def center(self, x, y, s, size=20, color=INK, bold=False):
        self.text(x, y, s, size, color, bold, "middle")

    def heading(self, x, y, letter, title, color):
        self.dot(x + 15, y - 8, 15, color)
        self.center(x + 15, y - 1, letter, 19, WHITE, True)
        self.text(x + 43, y, title, 25, INK, True)

    def arrow(self, x, y, color, direction=1):
        self.path(f"M{x-10*direction} {y-6} l{10*direction} 6 {-10*direction} 6 Z", color, 1, color)

    def outcome(self, x, y, success):
        self.dot(x, y, 15, TEAL if success else RUST)
        mark = "m-7 0 5 5 9 -10" if success else "m-5 -5 10 10 m0 -10 -10 10"
        self.path(f"M{x} {y} {mark}", WHITE, 3.3)

    def render(self):
        return "\n".join([*self.parts, "</g>", "</svg>", ""])


def policy_and_tools(f):
    """LoRA links are distinct from the frozen model. The two arrows form one tool turn."""
    for left, right in [([(81, 103), (81, 133), (81, 163)], [(111, 112), (111, 154)]),
                        ([(111, 112), (111, 154)], [(141, 103), (141, 133), (141, 163)])]:
        for x, y in left:
            for u, v in right:
                f.path(f"M{x} {y} L{u} {v}", "#88AAD2", 2)
    for x in (81, 141):
        for y in (103, 133, 163):
            f.dot(x, y, 6.5, WHITE, BLUE, 3)
    f.rect(99, 94, 24, 78, LILAC, VIOLET, 10, 2)
    for y in (112, 154):
        f.dot(111, y, 6.5, VIOLET)
    f.path("M166 119 H255", BLUE, 2.7)
    f.arrow(258, 119, BLUE)
    f.path("M258 147 H168", TEAL, 2.7)
    f.arrow(165, 147, TEAL, -1)
    f.center(212, 108, "Call", 18, BLUE, True)
    f.center(212, 173, "Result", 18, TEAL, True)
    f.rect(291, 97, 54, 64, MINT, TEAL, 7, 2.5)
    f.rect(282, 105, 54, 64, WHITE, TEAL, 7, 2.5)
    for y in (121, 136, 151):
        f.path(f"M292 {y-1} l3 3 5 -6 M307 {y} h17", TEAL, 2.5)
    f.center(111, 201, "Qwen3.5-4B", 21, BLUE, True)
    f.center(111, 225, "+ LoRA", 19, VIOLET, True)
    f.center(312, 201, "OrderEnv", 21, TEAL, True)
    f.center(312, 225, "Tool state", 18, MUTED)


def restore_icons(f):
    f.rect(56, 327, 52, 53, LILAC, "none", 13)
    f.path("M66 339 h32 v22 h-16 l-9 8 v-8 h-7 Z", VIOLET, 2.4, WHITE)
    f.path("M73 347 h18 M73 353 h11", VIOLET, 2.4)
    f.rect(56, 411, 52, 53, LILAC, "none", 13)
    f.path("M66 438 l16 8 16 -8 M66 446 l16 8 16 -8", VIOLET, 2.6)
    f.path("M66 430 l16 -8 16 8 -16 8 Z", VIOLET, 2.4, WHITE)


def recovery_figure():
    """A real parent and its four suffixes, with a schematic (not token-scaled) loss mask."""
    records = json.loads((MVP / "branches.json").read_text("utf-8"))
    example, = [r for r in records if r["parent"]["task_id"] == "train-0039"]
    parent, origin = example["parent"], example["origin"]
    protocol = json.loads((MVP / "summary.json").read_text("utf-8"))["protocol"]
    tasks = make_tasks("train", protocol["train_tasks"], protocol["seed"])
    task = next(t for t in tasks if t.task_id == parent["task_id"])
    order = next(o for o in task.orders if o.order_id == task.target_id)
    # The rejected stale write in this example leaves the order version unchanged.
    if (origin["error_turn"] != 3 or origin["error"] != "version_conflict" or parent["success"]
            or task.fault != "none" or len(parent["actions"]) != 6 or len(example["branches"]) != 4
            or len({b["sampling_seed"] for b in example["branches"]}) != 4):
        raise ValueError("Update the layout for the selected example")
    f = Figure(792, "Failure-conditioned resampling in RecoverAgent",
               "A failed training rollout forks after its first eligible tool error. Four suffixes "
               "share an error prefix and independently restored state. Rewards are centered within "
               "each group. Only newly sampled assistant tokens contribute to the clipped PPO update.")
    f.heading(40, 50, "a", "Multi-turn rollout", BLUE)
    policy_and_tools(f)
    f.path("M392 37 V111 M392 161 V224", RULE)
    f.path("M363 136 H416", BLUE, 3)
    f.arrow(418, 136, BLUE)
    f.heading(428, 50, "b", "Find the first eligible error in a failed rollout", BLUE)
    f.rect(1095, 21, 145, 39, PALE, "none", 19)
    f.center(1167, 47, parent["task_id"], 20, BLUE, True)

    # The original continuation establishes failure but is never passed to a child.
    f.path("M471 136 H719", BLUE, 4)
    f.path("M719 136 H1180", "#96A7BC", 3, dash="7 8")
    f.arrow(1182, 136, MUTED)
    labels = {"search_order": "Search", "get_order": "Read", "verify_order": "Verify"}
    for i, action in enumerate(parent["actions"]):
        call = json.loads(action)
        x = 471 + i * 124
        label = labels.get(call["name"], f"Write v{call['arguments'].get('version')}")
        if i == 1:
            label = f"Read v{order.version}"
        color = BLUE if i < 2 else RUST if i == 2 else MUTED
        f.center(x, 100, label, 20, color, i <= 2)
        if i == 2:
            f.path("M719 110 l26 26 -26 26 -26 -26 Z", WHITE, 2, RUST)
        else:
            f.dot(x, 136, 16, color if i < 2 else GRAY, WHITE, 2)
        f.center(x, 143, i + 1, 18, WHITE if i <= 2 else MUTED, True)
    f.outcome(1204, 136, False)
    f.center(1204, 100, "Failed", 20, RUST, True)
    f.path("M446 168 v5 q0 6 6 6 H616 q6 0 6 -6 v-5", "#89ABD2", 2)
    f.center(534, 207, "Shared history", 18, MUTED)
    f.path("M810 168 v5 q0 6 6 6 H1218 q6 0 6 -6 v-5", "#B4C0CE", 2)
    f.center(1017, 207, "Original suffix hidden from branches", 18, MUTED)
    f.path("M719 164 V182 M719 216 V221 Q719 236 704 236 H238 Q228 236 228 245", RUST, 2.8)
    f.center(719, 207, "Version conflict", 19, RUST, True)
    f.path("M220 242 h16 l-8 10 Z", RUST, 1, RUST)

    f.rect(26, 253, 1228, 300, WASH, "#AD9BD6", 22, 2, "8 7")
    f.heading(50, 299, "c", "Restore & resample", VIOLET)
    restore_icons(f)
    f.text(124, 349, "Error context", 21, INK, True)
    f.text(124, 374, f"{origin['prefix_length']} tokens incl. error", 18, MUTED)
    f.text(124, 433, "State snapshot", 21, INK, True)
    f.text(124, 458, "Orders, faults, RNG", 19, MUTED)
    f.path("M310 354 H324 C353 354 338 416 374 416 M310 438 H324 Q340 438 351 424 Q358 416 374 416",
           VIOLET, 2.8)
    f.text(56, 504, "One policy, four independent seeds", 19, VIOLET, True)
    f.text(56, 530, "Fresh state copy and 3 calls per branch", 18, MUTED)
    for x, title in [(526, "Step 4"), (690, "Step 5"), (854, "Step 6"),
                     (984, "Result"), (1088, "Reward"), (1192, "Adv.")]:
        f.center(x, 299, title, 19, MUTED, True)
    f.path("M1031 319 V525", "#D8CFEB", 1.8)
    for j, (child, adv) in enumerate(zip(example["branches"], example["advantages"], strict=True)):
        y = 335 + j * 54
        success = child["success"]
        color, fill = (TEAL, MINT) if success else (RUST, APRICOT)
        f.path(f"M374 416 C412 416 413 {y} 462 {y}", VIOLET, 2.8)
        f.arrow(463, y, VIOLET)
        for x in (584, 748, 912):
            end = x + (47 if x < 900 else 48)
            f.path(f"M{x} {y} H{end}", "#9C88CC", 2.5)
            f.arrow(end, y, "#8468BD")
        read, write, last = map(json.loads, child["actions"])
        if read["name"] != "get_order" or write["name"] != "update_order":
            raise ValueError("Expected the read and update pattern of train-0039")
        for x, label in [(526, f"Read v{order.version}"), (690, f"Write v{write['arguments']['version']}"),
                         (854, labels[last["name"]])]:
            change = x == 690
            f.rect(x - 58, y - 18, 116, 36, fill if change else WHITE,
                   color if change else "#C8BDE5", 18)
            f.center(x, y + 7, label, 19, color if change else INK, change)
        f.outcome(984, y, success)
        f.center(1088, y + 7, f"{child['reward']:.2f}".replace("-", "−"), 21, INK)
        f.center(1192, y + 7, f"{adv:+.2f}".replace("-", "−"), 22, color, True)
    f.dot(374, 416, 11, VIOLET, WHITE, 3)
    f.dot(374, 416, 3.2, WHITE)
    optimization(f, protocol["training"])
    return f.render()


def optimization(f, config):
    f.heading(39, 606, "d", "Within-group advantages", BLUE)
    f.heading(468, 606, "e", "Token mask", VIOLET)
    f.heading(943, 606, "f", "GRPO / PPO-Clip", TEAL)
    for x in (422, 896):
        f.path(f"M{x} 679 h29", MUTED, 2.8)
        f.arrow(x + 32, 679, MUTED)
    for y, name, color in [(649, "By task", BLUE), (692, "By error prefix", VIOLET)]:
        for i in range(4):
            f.dot(57 + i * 25, y, 9, color)
        f.text(167, y + 7, name, 21, color, True)
    f.text(43, 750, "A = reward − group mean", 22, INK, True)
    # Group the bits by span. A tool response is masked even between two new actions.
    for x, n, label, train in [(470, 4, "Prefix", False), (583, 2, "Gen", True),
                               (645, 2, "Tool", False), (707, 2, "Gen", True),
                               (769, 2, "Tool", False), (831, 2, "Gen", True)]:
        f.center(x + 13 * n - 1, 655, label, 17, VIOLET if train else MUTED, True)
        for i in range(n):
            left = x + i * 26
            f.rect(left, 669, 23, 35, VIOLET if train else GRAY, "none", 5)
            f.center(left + 11.5, 693, int(train), 19, WHITE if train else MUTED, True)
    f.text(469, 750, "1 = new assistant tokens only", 21, INK, True)
    # Two low-rank factors and their update. The base model is never stepped here.
    for x, y, w, h in [(960, 641, 2, 5), (987, 641, 5, 2)]:
        for a in range(w):
            for b in range(h):
                f.rect(x + a * 11, y + b * 11, 9, 9, TEAL if (a + b) % 3 else "#70BDAF", radius=2)
    f.path("M999 684 l10 10 18 -20", TEAL, 4)
    f.text(1061, 662, "Update LoRA", 23, TEAL, True)
    f.text(1061, 691, f"Clip ε = {config['ppo_clip']}", 20, MUTED)
    f.text(946, 750, "Skip zero advantages", 21, INK, True)


def group_mark(f, x, y, recovery, active):
    if recovery:
        f.path(f"M{x} {y-13} l13 13 -13 13 -13 -13 Z", VIOLET, 2, VIOLET if active else WASH)
    else:
        f.rect(x - 12, y - 10, 24, 20, BLUE if active else PALE,
               BLUE if active else "#B8CBE1", 4, 1.6)


def training_figure():
    report = json.loads((MVP / "summary.json").read_text("utf-8"))
    config = report["protocol"]["training"]
    size = config["groups_per_batch"]
    rows = [json.loads(s) for s in (MVP / "training.jsonl").read_text("utf-8").splitlines()]
    f = Figure(496, "Training signal by sampling batch",
               "Columns show sampled batches, with four groups per column. Solid marks denote groups "
               "with nonzero advantages. Diamonds identify recovery groups.")
    f.text(41, 54, "Training signal by sampling batch", 31, INK, True)
    f.text(42, 90, f"One column = {size} groups of {config['group_size']} trajectories each", 21, MUTED)
    for x, label, recovery in [(797, "Task", False), (978, "Recovery", True)]:
        for y, state, active in [(43, "active", True), (82, "flat", False)]:
            group_mark(f, x, y, recovery, active)
            f.text(x + 24, y + 7, f"{label} · {state}", 20, INK)
    f.path("M41 118 H1238 M41 296 H1238", RULE, 1.7)
    for name, title, y in [("grpo", "GRPO", 153), ("recovery", "GRPO + recovery", 335)]:
        data = [r for r in rows if r["policy"] == name]
        totals = report["training"][name]
        active_groups = recovery_active = recovery_groups = 0
        for i, row in enumerate(data):
            x = 304 + i * 33
            flat, nr = row["degenerate_groups"], row.get("recovery/groups", 0)
            nf = row.get("recovery/degenerate_groups", 0)
            # The top slot is a diamond only when a prefix was actually selected.
            if row["batch"] != i + 1 or not 0 <= nf <= nr <= 1 or not 0 <= flat - nf <= size - nr:
                raise ValueError("Unexpected batch order or group counts")
            active_groups += size - flat
            recovery_groups += nr
            recovery_active += nr - nf
            for slot in range(size):
                active = not nf if slot < nr else slot >= nr + flat - nf
                group_mark(f, x, y + slot * 29, slot < nr, active)
            if i in (0, len(data) - 1) or ((i + 1) % 5 == 0 and len(data) - i > 2):
                f.center(x, y + 128, i + 1, 18, MUTED)
        if (active_groups != totals["active_groups"] or recovery_active != totals["active_recovery_groups"]
                or recovery_groups != totals["recovery_groups"] or len(data) != totals["batches"]
                or len(data) * size != totals["groups"] or data[-1]["updates"] != totals["updates"]):
            raise ValueError("Training summary disagrees with batch logs")
        f.text(42, y + 14, title, 24, VIOLET if recovery_groups else BLUE, True)
        f.text(42, y + 53, f"{active_groups}/{totals['groups']} active groups", 21, INK, True)
        f.text(42, y + 86, f"{totals['updates']} updates", 19, MUTED)
        f.text(42, y + 127, f"{len(data)} batches", 18, MUTED)
        if recovery_groups:
            tokens = sum(r["recovery/loss_tokens"] for r in data)
            if tokens != totals["recovery_loss_tokens"]:
                raise ValueError("Recovery loss token mismatch")
            f.path("M1012 326 V433", "#CFC4E9", 2)
            f.text(1034, 351, f"{recovery_active}/{recovery_groups} active", 23, VIOLET, True)
            f.text(1034, 382, "recovery groups", 20, INK)
            f.text(1034, 423, f"{tokens:,} loss tokens", 21, VIOLET, True)
    return f.render()


def challenge_figure():
    """Preserve customer order so every mark can be compared vertically and horizontally."""
    summary = json.loads((CHALLENGE / "summary.json").read_text("utf-8"))
    rows = [json.loads(s) for s in (CHALLENGE / "evaluation.jsonl").read_text("utf-8").splitlines()]
    tasks, groups = replay_split(summary["protocol"], "test", rows)
    f = Figure(623, "Strict success on paired tasks",
               "Each row is one combination of order count, fault count and prompt. For each policy, "
               "the same eight customers appear in the same order. Crosses are failures.")
    f.text(40, 53, "Strict success on paired tasks", 31, INK, True)
    f.text(41, 90, "Each row shows the same eight customers in order. One rollout per policy and task.",
           21, MUTED)

    def mark(x, y, color):
        if color:
            f.dot(x, y, 9, color)
        else:
            f.dot(x, y, 9, APRICOT, RUST, 1.4)
            f.path(f"M{x-3.5} {y-3.5} l7 7 m0 -7 l-7 7", RUST, 2.4)

    for j, color in enumerate(("#536B85", BLUE, VIOLET)):
        mark(931 + 24 * j, 44, color)
    f.text(999, 51, "Success", 19, INK)
    mark(1124, 44, None)
    f.text(1144, 51, "Failure", 19, INK)
    for x, label in [(85, "Orders"), (204, "Faults"), (331, "Prompt")]:
        f.center(x, 152, label, 20, MUTED, True)
    f.path("M40 173 H1240 M40 361 H1240 M40 550 H1240", RULE, 2)
    f.path("M156 267 H1240 M156 455 H1240", RULE, 1.5)
    for y in (197, 291, 385, 479):
        f.rect(272, y + 26, 968, 42, "#F4F7FB", radius=8)
    for i, text in enumerate(("One", "Two")):
        f.center(85, 275 + 188 * i, text, 21, INK, True)
    for i in range(4):
        f.center(204, 228 + 94 * i, "One" if i % 2 == 0 else "Two", 20, INK)
    for i in range(8):
        f.center(331, 204 + i * 47, "Direct" if i % 2 == 0 else "Held out", 19, MUTED)
    cells = {}
    for key, task in tasks.items():
        cells.setdefault(factors(task), []).append(key)
    if len(cells) != 8 or any(len(ids) != 8 for ids in cells.values()):
        raise ValueError("The figure requires the full eight-customer paired design")
    for x, policy, label, color in [(426, "base", "Base", "#536B85"), (705, "grpo", "GRPO", BLUE),
                                    (984, "recovery", "GRPO + recovery", VIOLET)]:
        results = summary["evaluation"][policy]
        total = 0
        f.text(x - 9, 152, label, 21, color, True)
        for i, (flags, ids) in enumerate(sorted(cells.items())):
            y, score = 197 + i * 47, 0
            for j, key in enumerate(sorted(ids, key=lambda k: tasks[k].case)):
                cx = x + 24 * j + 8 * int(j >= 4)
                success = groups[policy][key]["success"]
                mark(cx, y, color if success else None)
                score += success
            name = "-".join(pair[flag] for flag, pair in zip(flags, FACTORS, strict=True))
            if score != results["cells"][name]["successes"]:
                raise ValueError(f"Incorrect cell count for {name}")
            f.text(x + 245, y + 7, f"{score}/8", 19, color, True, "end")
            total += score
        if total != results["successes"]:
            raise ValueError(f"Incorrect score for {policy}")
        f.text(x + 245, 152, f"{total}/64", 21, color, True, "end")
    f.text(41, 592, "Held-out prompts", 20, INK, True)
    f.text(224, 592, "Customers 1–4 use shipping tickets. Customers 5–8 use letters.", 20, MUTED)
    return f.render()


def phase5_figure():
    """Keep individual successes, partial progress and writes to protected orders visible."""
    report = json.loads((PHASE5 / "summary.json").read_text("utf-8"))
    cfg = report["protocol"]
    rows = [json.loads(s) for s in (PHASE5 / "development.jsonl").read_text("utf-8").splitlines()]
    scores, paired = development_results(cfg, rows, None)
    tasks = evaluation_tasks(cfg | {"evaluation_split": "dev"})
    cells = {(r["policy"], r["task_id"]): r for r in rows}
    if (scores != report["development"] or paired != report["trained_vs_base"]
            or len(tasks) != 16 or cfg["training"]["steps"] != 2):
        raise ValueError("Expected the paired two-step development run")
    f = Figure(399, "Paired results on multi-order tasks",
               "Two rollouts per column, one before and one after training. Check marks mean strict "
               "success. Fractions show incomplete verification. Crosses indicate unrequested writes.")
    f.text(40, 53, "Paired results on multi-order tasks", 31, INK, True)
    f.text(1238, 52, "Development set", 21, MUTED, True, "end")
    calls = cfg["rollout"]["max_tool_calls"]
    f.text(41, 90, f"One rollout per policy and task. Up to {calls} tool calls. Numbers identify the same task in both rows.",
           21, MUTED)
    f.path("M40 183 H1240 M40 325 H1240", RULE, 2)
    f.rect(32, 253, 1215, 60, WASH, radius=10)
    f.center(1184, 148, "Success", 21, MUTED, True)
    for policy, label, y, color in [("base", "Qwen3.5-4B", 220, BLUE),
                                    ("trained", "+ 2 LoRA steps", 282, VIOLET)]:
        f.text(41, y + 8, label, 22, color, True)
        f.center(1184, y + 8, f"{scores[policy]['successes']}/{len(tasks)}", 24, color, True)
    labels = ("Two direct edits", "Copy address", "Swap addresses", "Three direct edits")
    for i, (kind, label) in enumerate(zip(KINDS, labels, strict=True)):
        center = 325 + 225 * i
        items = [task for task in tasks if task.kind == kind]
        if len(items) != 4:
            raise ValueError("Expected four tasks per kind")
        f.center(center, 134, label, 21, INK, True)
        if i:
            f.path(f"M{center-112} 117 V308", RULE, 1.5)
        for j, task in enumerate(items):
            x, key = center - 75 + 50 * j, task.task_id
            changed = key in paired["wins"] + paired["losses"]
            if changed:
                f.rect(x - 23, 190, 46, 120, LILAC, VIOLET, 16, 1.8, "5 4")
            f.center(x, 169, key[-2:], 18, VIOLET if changed else MUTED, changed)
            for policy, y in (("base", 220), ("trained", 282)):
                row = cells[policy, key]
                p = row["progress"]
                if row["success"] or not p["protected_ok"]:
                    f.outcome(x, y, row["success"])
                else:
                    f.center(x, y + 7, f"{p['verified']}/{p['requested']}", 20, MUTED, True)
    f.outcome(55, 361, True)
    f.text(83, 368, "Complete", 20)
    f.text(237, 368, "1/2", 20, MUTED, True)
    f.text(284, 368, "Verified / requested", 20)
    f.outcome(556, 361, False)
    f.text(583, 368, "Unrequested write", 20)
    f.rect(838, 346, 30, 30, LILAC, VIOLET, 9, 1.8, "5 4")
    f.text(881, 368, "Changed success outcome", 20)
    return f.render()


def phase6_result_figure(report, rows):
    """Each dot is one observed test outcome. Pairwise bars use the same customers."""
    cfg = report["protocol"]
    scores, comparisons = test_results(cfg, rows)
    if scores != report["evaluation"] or comparisons != report["comparisons"]:
        raise ValueError("Mismatched formal test report")
    tasks = evaluation_tasks(cfg | {"evaluation_split": "test"})
    by_kind = {kind: [t.task_id for t in tasks if t.kind == kind] for kind in KINDS}
    if len(tasks) != 64 or any(len(keys) != 16 for keys in by_kind.values()):
        raise ValueError("Expected 16 independent customers for each task type")
    outcomes = {(r["policy"], r["task_id"]): r["success"] for r in rows}
    labels = (("base", "Base", MUTED), ("grpo", "GRPO", BLUE),
              ("recovery", "Recovery", VIOLET), ("margin", "Recovery + 1", VIOLET))
    f = Figure(688, "Paired results on 64 unseen customers",
               "Each column tracks one customer's strict outcome across four policies. "
               "Lower bars partition the same 64 pairs into wins, ties and losses for the first policy.")
    f.heading(38, 57, "A", "Strict success on 64 unseen customers", BLUE)
    f.text(40, 96, "One customer per column. Each policy gets one attempt per customer.", 21, MUTED)

    def mark(x, y, ok):
        if ok:
            f.dot(x, y, 4.3, TEAL)
        else:
            f.path(f"M{x-3.4} {y-3.4} l6.8 6.8 m0 -6.8 l-6.8 6.8", RUST, 2.5)

    mark(944, 48, True)
    f.text(963, 55, "Complete", 20)
    mark(1094, 48, False)
    f.text(1112, 55, "Incomplete", 20)
    f.path("M40 162 H1240 M40 352 H1240", RULE, 2)
    f.rect(32, 217, 1215, 42, PALE, radius=9)
    f.rect(32, 309, 1215, 42, WASH, radius=9)
    f.text(40, 143, "Policy", 20, MUTED, True)
    f.center(1195, 143, "Total", 20, INK, True)
    for j, (policy, name, color) in enumerate(labels):
        y = 191 + j * 46
        f.text(40, y + 7, name, 21, color, True)
        f.center(1195, y + 7, f"{scores[policy]['successes']}/64", 22, color, True)
    for k, (kind, title) in enumerate(zip(KINDS, ("Two edits", "Copy address", "Swap addresses",
                                                "Three edits"), strict=True)):
        x = 210 + 233 * k
        f.center(x + 101, 143, title, 20, INK, True)
        f.path(f"M{x-13} 123 V341", RULE, 1.5)
        for j, (policy, _, _) in enumerate(labels):
            y = 191 + j * 46
            for i, key in enumerate(by_kind[kind]):
                mark(x + 10 * i + (5 if i >= 8 else 0), y, outcomes[policy, key])
            f.text(x + 208, y + 6, f"{scores[policy]['by_condition'][kind]['successes']}/16",
                   17, INK, True, "end")
    f.path("M1131 123 V341", RULE, 1.5)
    f.heading(38, 413, "B", "Paired comparisons after 20 updates", VIOLET)
    f.text(1240, 413, "Recovery + 1 requires one spare call at the fork.", 20, MUTED, False, "end")
    f.text(40, 468, "First vs. second policy", 19, MUTED, True)
    for x, label, color in ((755, "Wins", TEAL), (845, "Ties", MUTED), (935, "Losses", RUST),
                            (1051, "Δ (pp)", INK), (1187, "Holm p", INK)):
        f.center(x, 468, label, 19, color, True)
    f.path("M40 483 H1240 M40 621 H1240", RULE, 2)
    for j, (key, title) in enumerate((
            ("margin_vs_recovery", "Recovery + 1 vs. Recovery"),
            ("recovery_vs_grpo", "Recovery vs. GRPO"),
            ("margin_vs_grpo", "Recovery + 1 vs. GRPO"))):
        y, pair = 507 + j * 45, comparisons[key]
        f.text(40, y + 7, title, 20, INK, True)
        left = 310
        parts = (len(pair["wins"]), pair["ties"], len(pair["losses"]))
        for x, count, color in zip((755, 845, 935), parts, (TEAL, "#CBD7E3", RUST), strict=True):
            if count:
                f.rect(left, y - 8, count * 6, 16, color, radius=2)
            left += count * 6
            f.center(x, y + 7, count, 20, MUTED if x == 845 else color, True)
        delta = pair["delta_pp"]
        f.center(1051, y + 7, f"{delta:+.2f}" if delta else "0.00", 20, INK, True)
        p = pair["holm_p"]
        f.center(1187, y + 7, f"{p:.3f}" if p >= .001 else "<0.001", 20, INK)
    f.text(40, 662, "Differences are in percentage points. Two-sided exact McNemar tests, Holm-adjusted across the three comparisons.",
           20, MUTED)
    return f.render()


def phase6_fork_figure(cfg, rows):
    """Draw the first mixed-outcome group of the ordinary recovery arm."""
    key = "train-p6-swap-0010"
    group = [r for r in rows if r["batch"] == 4 and r["task_id"] == key]
    kids = [r for r in group if "origin" in r]
    origin = kids[0]["origin"]
    parent, = [r for r in group if "origin" not in r and r["branch"] == origin["source_branch"]]
    child, = [r for r in kids if r["success"]]
    if (len(kids) != 4 or any(r["origin"] != origin for r in kids) or parent["success"]
            or origin["error_turn"] != 4 or origin["error"] != "version_conflict"):
        raise ValueError("Expected the original failed order swap")
    task, = [t for t in training_tasks(cfg) if t.task_id == key]
    left_calls = cfg["rollout"]["max_tool_calls"] - origin["error_turn"]
    mean = sum(r["reward"] for r in kids) / len(kids)
    if any(abs(r["reward"] - mean - r["advantage"]) > 1e-12 for r in kids):
        raise ValueError("Incorrect advantages in training example")
    env, errors = OrderEnv(task), set()
    history = [execute_action(env, action, errors) for action in parent["actions"][:4]]
    left, right = [step[1]["order"] for step in history[1:3]]
    if left["item"] != "lamp" or right["item"] != "keyboard" or history[-1][1].get("ok"):
        raise ValueError("Unexpected prefix for the swap")
    trace, failures = [], set()
    for action in child["actions"]:
        call, obs, _ = execute_action(env, action, failures)
        item = env.orders[call.arguments["order_id"]].item
        if call.name == "get_order":
            label, detail = f"Read {item}", f"Version {obs['order']['version']}"
        elif call.name == "update_order":
            label = f"{item.title()} · v{call.arguments['version']}"
            detail = {"temporary_failure": "Temp. failure", "version_conflict": "Version conflict",
                      None: "Saved"}[obs.get("error")]
        else:
            label, detail = f"Check {item}", "Verified"
            if not obs.get("matches"):
                raise ValueError("Expected a matching check")
        trace.append((label, detail, obs["ok"]))
    if len(trace) != 8 or not env.success:
        raise ValueError("Expected the original eight-step successful continuation")

    f = Figure(578, "Recovering an address swap",
               "A failed write used the wrong lamp version. Four suffixes share its error feedback. "
               "Only one swapped and verified both addresses. The lower timeline shows those eight calls.")
    f.text(40, 54, "Recovering an address swap", 32, INK, True)
    f.text(1240, 52, f"Training batch 4   /   {key}", 21, MUTED, True, "end")
    f.heading(40, 117, "A", "Shared error prefix", BLUE)
    f.text(517, 116, f"{origin['prefix_length']} tokens", 20, MUTED, True, "end")
    f.rect(40, 143, 480, 205, PALE, "#C5D9EF", 15)
    for i, label in enumerate(("List customer orders", f"Read lamp · v{left['version']}",
                               f"Read keyboard · v{right['version']}")):
        y = 176 + 47 * i
        f.dot(73, y - 7, 13, BLUE)
        f.center(73, y - 1, i + 1, 17, WHITE, True)
        f.text(100, y, label, 20, INK, True)
        if i:
            f.text(494, y, (left, right)[i - 1]["address"], 20, MUTED, False, "end")
    f.rect(50, 287, 460, 50, APRICOT, radius=10)
    f.dot(73, 312, 13, RUST)
    f.center(73, 318, 4, 17, WHITE, True)
    f.text(100, 319, f"Write lamp · v{history[-1][0].arguments['version']}", 20, RUST, True)
    f.text(494, 319, "Version conflict", 20, RUST, True, "end")

    f.heading(638, 117, "B", "Four independent continuations", VIOLET)
    for x, label in ((683, "Branch"), (796, "Calls"), (920, "Outcome"), (1060, "Reward"), (1185, "Advantage")):
        f.center(x, 164, label, 19, MUTED, True)
    f.path("M632 178 H1240", RULE, 2)
    f.path("M520 312 H570 V202", VIOLET, 2.5)
    for i, r in enumerate(kids):
        y = 202 + i * 41
        if r["success"]:
            f.rect(630, y - 19, 612, 39, MINT, radius=10)
        f.path(f"M570 {y} H619", VIOLET, 2.5)
        f.arrow(620, y, VIOLET)
        f.dot(570, y, 4.3, VIOLET)
        f.center(683, y + 7, r["branch"], 20, INK, True)
        f.center(796, y + 7, f"{len(r['actions'])}/{left_calls}", 20)
        f.center(920, y + 7, "Success" if r["success"] else "Failure", 20,
                 TEAL if r["success"] else RUST, True)
        f.center(1060, y + 7, f"{r['reward']:+.2f}", 20)
        f.center(1185, y + 7, f"{r['advantage']:+.2f}", 20, VIOLET, True)
    f.path("M570 312 V325", VIOLET, 2.5)
    f.heading(40, 405, "C", "Successful suffix", TEAL)
    f.text(1240, 405, "The original rollout failed. This branch completed both checks.", 20, MUTED, False, "end")
    for i, (label, detail, ok) in enumerate(trace):
        x = 108 + 152 * i
        if i < 7:
            f.path(f"M{x+22} 488 h103", RULE, 3)
            f.arrow(x + 130, 488, "#93A9BE")
        f.center(x, 454, label, 19, INK, True)
        f.outcome(x, 488, ok)
        f.center(x, 539, detail, 19, TEAL if ok else RUST, True)
    return f.render()


def phase7_figure():
    """Show every sampled suffix and every paired development outcome, including failures."""
    recorded = json.loads((PHASE7 / "summary.json").read_text("utf-8"))
    cfg = recorded["protocol"]
    arms = (("recovery", "Tool feedback", BLUE), ("semantic", "Semantic first", VIOLET))
    training = {arm: pilot_rows(PHASE7, f"training-{arm}") for arm, _, _ in arms}
    dev = pilot_rows(PHASE7, "development")
    report = pilot_summary(cfg, training, recorded["optimizer_evidence"], dev)
    if recorded != report or any(len(t["forks"]) != 4 for t in report["training"].values()):
        raise ValueError("Expected the four audited forks of each Phase 7 arm")
    f = Figure(678, "Recovery timing and paired development outcomes",
               "The top rows show the split before a risky action or after a tool error. "
               "Each group contains four resampled continuations. The bottom rows compare strict "
               "successes on the same 32 development customers, with one training seed.")

    def mark(x, y, success):
        if success:
            f.dot(x, y, 6.3, TEAL)
        else:
            f.path(f"M{x-4} {y-4} l8 8 m0 -8 l-8 8", RUST, 2.6)

    f.heading(38, 55, "A", "Training   /   Where each group branches", VIOLET)
    for x, ok, name in ((943, True, "Complete"), (1094, False, "Incomplete")):
        mark(x, 47, ok)
        f.text(x+18, 54, name, 20)
    f.text(40, 94, "Before a risky action or after a tool error. Each mark shows one of four continuations.", 21, MUTED)
    f.text(40, 140, "Selection rule", 20, MUTED, True)
    f.center(1185, 140, "Success", 20, MUTED, True)
    f.path("M40 156 H1240 M40 313 H1240", RULE)
    for j, (arm, name, color) in enumerate(arms):
        t = report["training"][arm]
        y = 196 + 77*j
        f.text(40, y+7, name, 21, color, True)
        f.center(1185, y+7, f"{t['recovery']['successes']}/{t['recovery']['episodes']}", 23, color, True)
        for i, fork in enumerate(t["forks"]):
            x = 325 + 225*i
            batch, origin = fork["batch"], fork["origin"]
            if not j:
                f.center(x, 140, f"Batch {batch}", 20, INK, True)
                f.path(f"M{x-113} 120 V305", RULE, 1.5)
            before = origin["error"] in SEMANTIC_ERRORS
            timing = "Before" if before else "After"
            f.rect(x-100, y-33, 200, 66, WASH if before else PALE, radius=10)
            f.center(x, y-6, f"{timing} call {origin['error_turn']}", 20, VIOLET if before else BLUE, True)
            for row in training[arm]:
                if "origin" in row and row["batch"] == batch:
                    mark(x-42+28*row["branch"], y+15, row["success"])
    f.path("M1112 120 V305", RULE, 1.5)

    f.heading(38, 371, "B", "Development   /   Strict task success", BLUE)
    f.text(1240, 370, "32 customers   ·   4 updates per LoRA   ·   1 seed", 21, MUTED, False, "end")
    f.text(40, 420, "Policy", 20, MUTED, True)
    f.center(1185, 420, "Total", 20, MUTED, True)
    f.path("M40 436 H1240 M40 592 H1240", RULE)
    tasks = evaluation_tasks(cfg | {"evaluation_split": "dev"})
    outcome = {(r["policy"], r["task_id"]): r["success"] for r in dev}
    pair = report["semantic_vs_recovery"]
    rows = (("base", "Base", MUTED), *arms)
    x = 212
    for kind, name in (("copy", "Copy address"), ("swap", "Swap addresses"), ("triple", "Three edits")):
        keys = [t.task_id for t in tasks if t.kind == kind]
        width = 21*len(keys) + 76
        f.path(f"M{x} 401 V583", RULE, 1.5)
        f.center(x+width/2, 420, name, 20, INK, True)
        for i, key in enumerate(keys):
            cx = x + 21*(i+1)
            if key in pair["wins"] + pair["losses"]:
                f.rect(cx-10, 491, 20, 90, LILAC, VIOLET, 9, 1.4)
            for j, (policy, _, _) in enumerate(rows):
                mark(cx, 464+48*j, outcome[policy, key])
        for j, (policy, _, _) in enumerate(rows):
            group = report["development"][policy]["by_condition"][kind]
            f.text(x+width-13, 471+48*j, f"{group['successes']}/{group['episodes']}", 19, INK, True, "end")
        x += width
    f.path(f"M{x} 401 V583", RULE, 1.5)
    for j, (policy, name, color) in enumerate(rows):
        t = report["development"][policy]
        f.text(40, 471+48*j, name, 21, color, True)
        f.center(1185, 471+48*j, f"{t['successes']}/{t['episodes']}", 23, color, True)
    f.rect(41, 619, 16, 26, LILAC, VIOLET, 7, 1.4)
    f.text(73, 640, "LoRA disagreement", 20, MUTED)
    f.text(330, 640, "Semantic first vs. tool feedback", 20, INK, True)
    f.text(669, 640, f"W / T / L    {len(pair['wins'])} / {pair['ties']} / {len(pair['losses'])}", 20, VIOLET, True)
    f.text(1240, 640, f"Exact McNemar p = {pair['exact_p']:.2f}", 20, MUTED, False, "end")
    return f.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check SVGs without modifying files")
    args = parser.parse_args()
    formal = json.loads((PHASE6 / "summary.json").read_text("utf-8"))
    evaluation = [json.loads(s) for s in (PHASE6 / "evaluation.jsonl").read_text("utf-8").splitlines()]
    recovery = [json.loads(s) for s in (PHASE6 / "training-recovery.jsonl").read_text("utf-8").splitlines()]
    figures = {"recovery-training.svg": recovery_figure(),
               "training-groups.svg": training_figure(),
               "challenge-results.svg": challenge_figure(),
               "phase5-development.svg": phase5_figure(),
               "phase6-results.svg": phase6_result_figure(formal, evaluation),
               "phase6-fork.svg": phase6_fork_figure(formal["protocol"], recovery),
               "phase7-results.svg": phase7_figure()}
    for name, svg in figures.items():
        path = OUT / name
        if args.check:
            if not path.exists() or path.read_text("utf-8") != svg:
                raise SystemExit(f"Stale or missing figure: {name}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8", newline="\n")
        print("Checked" if args.check else "Wrote", name)


if __name__ == "__main__":
    main()
