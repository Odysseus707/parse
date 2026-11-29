import json

from parse.capture import EventLog, run_tracked


def events(log):
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def test_shell_run_records_reads_writes_and_deletes(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("input\n")
    (ws / "c.txt").write_text("doomed\n")
    (ws / "step.py").write_text(
        "import os\n"
        "data = open('a.txt').read()\n"
        "open('b.txt', 'w').write(data.upper())\n"
        "os.remove('c.txt')\n"
    )
    log = EventLog(tmp_path / "hist" / "events.jsonl", "sess_test")

    run = run_tracked("python step.py", ws, log, intent="uppercase a into b",
                      check=lambda out: True, check_name="always")

    assert run.exit_code == 0, run.stderr
    used = {(e["path"], e["evidence"]) for e in run.used}
    # a.txt is read inside the script (audit hook); step.py is named on the command line
    assert used == {("a.txt", "audit-hook"), ("step.py", "command-line")}
    assert [e["path"] for e in run.generated] == ["b.txt"]
    assert run.deleted == ["c.txt"]

    kinds = [e["event_type"] for e in events(log)]
    # 3 pre-existing files registered, then b.txt created, c.txt deleted, one transform
    assert kinds.count("artifact.created") == 4
    assert kinds.count("artifact.deleted") == 1
    transform = next(e for e in events(log) if e["event_type"] == "artifact.transform.recorded")
    assert transform["payload"]["instrument"]["script_version"] == 1
    assert transform["payload"]["annotation"] == "uppercase a into b"
    assert transform["payload"]["outcome"]["check"] == {"name": "always", "passed": True}


def test_shell_write_and_restore_are_versioned(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    log = EventLog(tmp_path / "hist" / "events.jsonl", "sess_test")
    run_tracked("echo one > p.json", ws, log)
    run_tracked("echo two > p.json", ws, log)
    run_tracked("echo one > p.json", ws, log)

    chain = log.registry.versions["p.json"]
    assert [v.version for v in chain] == [1, 2, 3]
    moved = [e for e in events(log) if e["event_type"] == "artifact.alias.moved"]
    assert len(moved) == 1 and moved[0]["payload"]["restored_from_version"] == 1


def test_log_is_rebuilt_on_reopen(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    path = tmp_path / "hist" / "events.jsonl"
    run_tracked("echo x > f.txt", ws, EventLog(path, "s"))
    reopened = EventLog(path, "s")
    run_tracked("echo y > f.txt", ws, reopened)
    assert [v.version for v in reopened.registry.versions["f.txt"]] == [1, 2]
