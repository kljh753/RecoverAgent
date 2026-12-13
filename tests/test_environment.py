import pytest

from recoveragent.environment import OrderEnv
from recoveragent.protocol import Call, parse_call
from recoveragent.tasks import make_tasks


def write(env, **overrides):
    task = env.task
    args = dict(order_id=task.target_id, version=env.orders[task.target_id].version,
                address=task.destination)
    return env.execute(Call("update_order", args | overrides))


def test_dataset():
    train, test = make_tasks("train", 100), make_tasks("test", 50)
    assert train == make_tasks("train", 100)
    assert train != make_tasks("train", 100, 43)
    assert len({o.order_id for t in train + test for o in t.orders}) == 450
    assert not {t.instruction for t in train} & {t.instruction for t in test}
    assert all(not OrderEnv(t).success for t in train + test)


def test_read_update_and_verify():
    task = make_tasks("train", 4)[3]
    env = OrderEnv(task)
    found = env.execute(Call("search_order", {"customer": task.orders[0].customer}))
    assert len(found["orders"]) == 3
    key = {"order_id": task.target_id}
    data = env.execute(Call("get_order", key))["order"]
    version = data["version"]
    data["address"] = task.destination
    verify = Call("verify_order", key | {"address": task.destination})
    assert not env.execute(verify)["matches"]
    assert write(env)["version"] == version + 1
    assert env.execute(verify)["matches"] and env.success
    assert write(env, version=version)["error"] == "version_conflict"
    other = next(o for o in task.orders if o.order_id != task.target_id)
    assert write(env, order_id=other.order_id, version=other.version)["ok"]
    assert not env.success


@pytest.mark.parametrize("idx,code", [(0, "version_conflict"), (1, "temporary_failure"),
                                      (2, "invalid_argument")])
def test_replay_and_branch_isolation(idx, code):
    env = OrderEnv(make_tasks("train", 3)[idx])
    before = env.snapshot()
    assert write(env)["error"] == code
    after = env.snapshot()
    replay = OrderEnv.restore(before)
    assert write(replay)["error"] == code and replay.snapshot() == after
    if idx == 0:
        assert before.rng_state != after.rng_state
        assert env.orders[env.task.target_id].address != env.task.destination
    else:
        assert before.orders == after.orders
    left, right = OrderEnv.restore(after), OrderEnv.restore(after)
    if idx == 2:
        assert write(left)["error"] == code
    assert write(left, address="CN:" + env.task.destination)["ok"]
    assert left.success and not right.success and not env.success
    assert right.snapshot() == after == env.snapshot()


@pytest.mark.parametrize("change", [{"version": True}, {"version": 0}, {"address": ""},
                                     {"version": "3"}, {"address": "CN:"}, {"extra": 3}])
def test_invalid_write_is_atomic(change):
    env = OrderEnv(make_tasks("demo", 1)[0])
    original = env.snapshot()
    assert write(env, **change)["error"] == "invalid_argument"
    assert env.snapshot() == original


@pytest.mark.parametrize("text", ["ok", "null", "[]", '{"name":"a","arguments":[]}',
                                  '{"name":"a","arguments":{"version":NaN}}',
                                  '{"name":"a","arguments":{"version":1e999}}',
                                  '{"name":"a","name":"b","arguments":{}}',
                                  '{"name":"a","arguments":{}} {}'])
def test_bad_json(text):
    with pytest.raises(ValueError):
        parse_call(text)
