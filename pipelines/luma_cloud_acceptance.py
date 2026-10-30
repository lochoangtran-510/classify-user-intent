"""Operator-only isolated container drills. Never mounts live user data writable.

Run on the pilot VM with already-tested images. Faults and synthetic HTTP writes
are confined to a new /var/tmp/luma-acceptance-* directory, with no external network.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from pipelines import luma_cloud_release as release
from pipelines.luma_cloud_snapshot import inventory


def command(*args, input=None, timeout=300):
    return subprocess.run(args, input=input, check=True, capture_output=True, text=True, timeout=timeout).stdout


def new_root(path):
    path = Path(path).resolve()
    if path.parent != Path('/var/tmp') or not path.name.startswith('luma-acceptance-'):
        raise ValueError('Drill requires a new /var/tmp/luma-acceptance-* directory')
    path.mkdir(mode=0o700, exist_ok=False)
    return path


def compose(root):
    return ['docker', 'compose', '-f', str(root / 'compose.json')]


def client(root, code, payload=None):
    prelude = "import json,sys,httpx; x=json.load(sys.stdin); c=httpx.Client(base_url='http://127.0.0.1:8000',timeout=30);\n"
    return json.loads(command(*compose(root), 'exec', '-T', 'assistant', 'python', '-c', prelude + code,
                              input=json.dumps(payload)))


def configure_app(root, image, manifest):
    for name in ('app', 'config'):
        (root / name).mkdir(mode=0o700)
        os.chown(root / name, 1000, 1000)
    (root / 'config/assistant_modal_manifest.json').write_bytes(Path(manifest).read_bytes())
    (root / 'config/application.yaml').write_text('''app:
  name: isolated-acceptance
  environment: ci
paths:
  runtime_dir: /data
  database: /data/app.db
  artifact_dir: /data/artifacts
  local_registry: /data/registry.json
  deployment_pointer: /data/current.json
model:
  backend: mock
  version: ci-mock-v1
  schema_version: ci-schema-v1
  serving_manifest: /run/luma/assistant_modal_manifest.json
monitoring:
  window_size: 10
  ood_threshold: 0.70
  ood_rate_threshold: 0.25
  minimum_samples: 5
registry:
  backend: local
  model_name: isolated-acceptance
  tracking_uri: http://127.0.0.1:5000
quality_gate:
  max_old_f1_drop: 0.02
  min_new_f1: 0.80
  max_overall_f1_drop: 0.01
''')
    for path in (root / 'config').iterdir():
        os.chown(path, 1000, 1000)
        path.chmod(0o400)
    base = {'image': image, 'pull_policy': 'never', 'user': '1000:1000',
            'network_mode': 'none', 'read_only': True, 'tmpfs': ['/tmp'],
            'cap_drop': ['ALL'], 'security_opt': ['no-new-privileges:true'],
            'restart': 'no', 'mem_limit': '768m',
            'logging': {'driver': 'json-file', 'options': {'max-size': '5m', 'max-file': '2'}}}
    health = lambda url: {'test': ['CMD', 'python', '-c',
        f"import urllib.request; urllib.request.urlopen({url!r},timeout=3)"],
        'interval': '2s', 'timeout': '5s', 'retries': 30, 'start_period': '10s'}
    config = {'name': root.name, 'services': {
        'assistant': {**base,
            'command': ['uvicorn', 'apps.assistant.main:app', '--host', '127.0.0.1', '--port', '8000', '--no-access-log'],
            'environment': {'INTENT_MLOPS_CONFIG': '/run/luma/application.yaml',
                'SUPPORT_DEMO_LOGIN': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
            'volumes': [f'{root / "app"}:/data', f'{root / "config"}:/run/luma:ro'],
            'healthcheck': health('http://127.0.0.1:8000/ready')},
        'staff': {**base,
            'command': ['python', '-m', 'streamlit', 'run', 'apps/assistant/agent_app.py', '--server.address', '127.0.0.1', '--server.port', '8502'],
            'healthcheck': health('http://127.0.0.1:8502/_stcore/health')},
    }}
    release.write(root / 'compose.json', config)


CREATE = '''
assert c.get('/assistant/api/meta').raise_for_status().json()['model_backend']=='mock'
token=c.post('/assistant/api/demo/login',json={'profile_id':'customer-linh'}).raise_for_status().json()['access_token']
h={'Authorization':'Bearer '+token,'Idempotency-Key':x+'-request'}
p={'text':'Please remind me to check isolated rollback acceptance.'}
r=c.post('/assistant/api/requests',headers=h,json=p).raise_for_status().json()
ah={'Authorization':'Bearer '+token,'Idempotency-Key':x+'-activity'}
ap={'request_id':r['id'],'kind':'reminder','parameters':{'title':'Isolated acceptance '+x,'due_at':'2099-11-01T09:00:00+07:00'},'confirmed':True}
a=c.post('/assistant/api/activities',headers=ah,json=ap).raise_for_status().json()
print(json.dumps({'request':r,'activity':a,'headers':h,'payload':p,'activity_headers':ah,'activity_payload':ap}))
'''
VERIFY = '''
for saved in x:
 assert c.post('/assistant/api/requests',headers=saved['headers'],json=saved['payload']).raise_for_status().json()==saved['request']
 for _ in range(2):
  assert c.post('/assistant/api/activities',headers=saved['activity_headers'],json=saved['activity_payload']).raise_for_status().json()==saved['activity']
 assert c.get('/assistant/api/activities/'+saved['activity']['id'],headers=saved['headers']).raise_for_status().json()==saved['activity']
other=c.post('/assistant/api/demo/login',json={'profile_id':'customer-minh'}).raise_for_status().json()['access_token']
assert c.get('/assistant/api/activities/'+x[-1]['activity']['id'],headers={'Authorization':'Bearer '+other}).status_code==404
print(json.dumps({'requests_verified':len(x),'activity_receipts_verified':len(x),'repetitions':2,'cross_user_access_rejected':True}))
'''


def rollback(root, artifact, previous, manifest):
    root = new_root(root)
    started = time.monotonic()
    configure_app(root, previous, manifest)
    original_probe = release.probe_release
    records = []
    at_failure = None
    activated_image = None
    try:
        command(*compose(root), 'up', '-d', '--wait', '--wait-timeout', '120')
        records.append(client(root, CREATE, 'before-release'))
        initial = inventory(root / 'app/app.db')

        def write_after_ready(argv, frozen, manifest_path):
            nonlocal at_failure, activated_image
            result = original_probe(argv, frozen, manifest_path)
            if len(records) == 1:
                container = command(*compose(root), 'ps', '-q', 'assistant').strip()
                activated_image = json.loads(command('docker', 'inspect', container))[0]['Image']
                if activated_image == previous:
                    raise ValueError('Two distinct tested images required')
                records.append(client(root, CREATE, 'after-release-before-failure'))
                at_failure = inventory(root / 'app/app.db')
            return result

        # Preserve the real readiness probe. The wrapper supplies a real HTTP write
        # after activation and before deploy()'s explicit rehearsal fault.
        release.probe_release = write_after_ready
        deployed = release.deploy(artifact, root, inject_failure=True)
        assert deployed['status'] == 'rolled_back' and len(records) == 2
        assert inventory(root / 'app/app.db') == at_failure
        container = command(*compose(root), 'ps', '-q', 'assistant').strip()
        assert json.loads(command('docker', 'inspect', container))[0]['Image'] == previous
        verified = client(root, VERIFY, records)
        final = inventory(root / 'app/app.db')
        for name in ('support_requests', 'assistant_activities', 'assistant_activity_receipts'):
            assert final[name] == at_failure[name]
            assert final[name]['count'] == initial[name]['count'] + 1
        report = {'schema': 'luma-real-container-rollback-v1', 'status': 'passed',
                  'observed_at': datetime.now(UTC).isoformat(), 'seconds': time.monotonic() - started,
                  'previous_image': previous, 'activated_image': activated_image,
                  'restored_image': previous, 'deployment': deployed,
                  'new_write_committed_after_activation': True, 'new_write_preserved_after_rollback': True,
                  'database_inventory_unchanged_by_rollback': True, 'receipt_replay': verified,
                  'fault': 'explicit failure after real readiness and new HTTP activity commit',
                  'isolation': 'synthetic database; network none; no public ports or GPU credentials',
                  'production_data_modified': False}
        release.write(root / 'report.json', report)
        return report
    finally:
        release.probe_release = original_probe
        command(*compose(root), 'down', '--timeout', '20')


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--artifact', required=True)
    p.add_argument('--previous-image', required=True)
    p.add_argument('--manifest', required=True)
    args = p.parse_args()
    print(json.dumps(rollback(args.root, args.artifact, args.previous_image, args.manifest), indent=2))
