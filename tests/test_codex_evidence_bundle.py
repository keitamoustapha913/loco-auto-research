"""Exercise evidence mounting and launch failures with an offline sandbox probe."""
import errno
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from orchestrator import autonomy, codex_runner, codex_sandbox
from orchestrator.campaign_state import CampaignState
from orchestrator.state_store import StateStore
from test_time_campaigns import simple


REPO = Path(__file__).resolve().parents[1]
OVERFLOW = 'bwrap: Exceeded maximum number of arguments 9000'


@pytest.fixture(autouse=True)
def synthetic_launcher_dependencies(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    auth = home / '.codex/auth.json'
    auth.parent.mkdir(parents=True)
    auth.write_text('{}')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(shutil, 'which', lambda name: '/usr/bin/bwrap' if name == 'bwrap' else '/usr/bin/python3')


@pytest.fixture
def schema(tmp_path):
    path = tmp_path / 'schema.json'
    path.write_text('{"type":"object","properties":{},"required":[],"additionalProperties":false}')
    return path


@pytest.mark.parametrize('live_sandbox', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        os.getenv('LOCO_TEST_BWRAP') != '1', reason='explicit Linux namespace integration')),
])
def test_thousand_evidence_records_are_readable_in_one_read_only_mount(tmp_path, monkeypatch, schema, live_sandbox):
    monkeypatch.setenv('LOCO_LEDGER', str(tmp_path / 'ledger.sqlite'))
    snapshots = tmp_path / 'research_evidence'
    snapshots.mkdir()
    (snapshots / 'unapproved.txt').write_text('outside the bundle')
    refs = {}
    for i in range(1000):
        for name in ('model.py', 'configuration.json', 'evidence.json'):
            alias = f'run-{i}/{name}'
            source = snapshots / alias
            source.parent.mkdir(exist_ok=True)
            source.write_text(alias)
            refs[alias] = source
    refs['cumulative/evidence.json'] = snapshots / 'cumulative.json'
    refs['cumulative/evidence.json'].write_text('history')
    roots = []

    def run(command, **kwargs):
        assert len(command) < 200
        dest = command.index('/workspace/evidence')
        assert command[dest - 2] == '--ro-bind'
        roots.append(Path(command[dest - 1]))
        output = Path(command[command.index('/output', command.index('--bind')) - 1])
        assert not roots[-1].is_relative_to(output)
        if not live_sandbox:
            assert len(list(roots[-1].rglob('*.*'))) == len(refs)
            assert all((roots[-1] / alias).read_bytes() == source.read_bytes()
                       for alias, source in refs.items())
            assert not (roots[-1] / 'unapproved.txt').exists()
            (output / 'response.json').write_text('{}')
            return SimpleNamespace(returncode=0, stderr='')
        script = """
from pathlib import Path
import errno
root = Path('/workspace/evidence')
assert len(list(root.rglob('*.*'))) == 3001
for i in range(1000):
    for name in ('model.py', 'configuration.json', 'evidence.json'):
        alias = f'run-{i}/{name}'
        assert (root / alias).read_text() == alias
assert (root / 'cumulative/evidence.json').read_text() == 'history'
assert not (root / 'unapproved.txt').exists()
try:
    (root / 'run-0/model.py').write_text('denied')
except OSError as exc:
    assert exc.errno == errno.EROFS
else:
    raise AssertionError('evidence mount is writable')
Path('/output/response.json').write_text('{}')
"""
        return subprocess.run(command[:command.index('--')] + ['--', '/usr/bin/python3', '-c', script],
                              capture_output=True, text=True, timeout=30)

    monkeypatch.setattr(codex_runner, 'run_cancellable', run)
    assert codex_runner.invoke('researcher', REPO, schema, 'fixture',
                               personal_mode=True, reference_files=refs)['response'] == {}
    assert roots and not roots[0].exists()


@pytest.mark.parametrize('invalid_alias', [True, False])
def test_bundle_rejects_unapproved_alias_or_source(tmp_path, monkeypatch, schema, invalid_alias):
    monkeypatch.setenv('LOCO_LEDGER', str(tmp_path / 'ledger.sqlite'))
    snapshots = tmp_path / 'research_evidence'
    snapshots.mkdir()
    source = (snapshots if invalid_alias else tmp_path) / 'evidence.json'
    source.write_text('fixture')
    alias = '../evidence.json' if invalid_alias else 'run/evidence.json'
    monkeypatch.setattr(codex_runner, 'run_cancellable', lambda *a, **k: pytest.fail('unexpected launch'))
    with pytest.raises(PermissionError):
        codex_runner.invoke('critic', REPO, schema, 'fixture', personal_mode=True,
                            reference_files={alias: source})


@pytest.mark.parametrize('failure', ['preflight', 'bubblewrap', 'os'])
def test_argument_overflow_fails_campaign_without_retry(tmp_path, monkeypatch, schema, failure):
    store = StateStore(tmp_path / 'ledger.sqlite')
    campaigns = CampaignState(store)
    cid = campaigns.create(simple('new'))
    command = ['bwrap', *(['fixture'] * 9100 if failure == 'preflight' else []), '--', '/bin/true']
    monkeypatch.setattr(codex_sandbox, 'command', lambda *a, **k: command)
    monkeypatch.setattr(autonomy, 'preflight', lambda *a: None)
    attempts, launches = [], []

    def run(*a, **k):
        launches.append(1)
        if failure == 'os':
            raise OSError(errno.E2BIG, 'Argument list too long')
        return SimpleNamespace(returncode=1, stderr=OVERFLOW)

    def cycle(*a):
        attempts.append(1)
        if len(attempts) > 1:
            pytest.fail('deterministic launch failure was retried')
        codex_runner.invoke('researcher', REPO, schema, 'fixture', personal_mode=True)

    monkeypatch.setattr(codex_runner, 'run_cancellable', run)
    monkeypatch.setattr(autonomy, 'run_cycle', cycle)
    autonomy._run_forever(cid, tmp_path, store.path, idle_seconds=0)
    row = campaigns.get(cid)
    assert row['status'] == 'FAILED'
    assert 'argument' in row['reason']
    assert ('OS argument size limit' if failure == 'os' else '9000') in row['reason']
    assert len(attempts) == 1
    assert len(launches) == (0 if failure == 'preflight' else 1)
    assert sum(e['kind'] == 'SAFETY_HALTED' for e in campaigns.events(cid)) == 1


@pytest.mark.parametrize('writable_mount', ['candidate', 'output'])
def test_evidence_staging_cannot_overlap_a_writable_mount(tmp_path, monkeypatch, schema, writable_mount):
    monkeypatch.setenv('LOCO_LEDGER', str(tmp_path / 'ledger.sqlite'))
    snapshot = tmp_path / 'research_evidence/evidence.json'
    snapshot.parent.mkdir()
    snapshot.write_text('{}')
    repo = tmp_path / 'repo'
    candidate = repo / 'candidates/worktrees/fixture/candidates/fixture'
    candidate.mkdir(parents=True)
    output = tmp_path / 'output'
    output.mkdir()
    destination = (candidate if writable_mount == 'candidate' else output) / 'bundle'
    with pytest.raises(PermissionError, match='outside writable mounts'):
        codex_sandbox.command(repo, 'implementer', schema, output / 'response.json', 'fixture',
                              candidate, reference_files={'cumulative/evidence.json': snapshot},
                              evidence_dir=destination)
    assert not destination.exists()
