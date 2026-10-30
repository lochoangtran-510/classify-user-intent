"""Recover the private GCS snapshot into new, network-isolated containers.

The original image digests and private config are recovered, never rebuilt.
Only the isolated proxy gets a fresh internal test certificate. No public ports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from pipelines.luma_cloud_acceptance import command, new_root
from pipelines.luma_cloud_release import write
from pipelines.luma_cloud_snapshot import Snapshot, inventory, sha


def remap(value, root):
    if isinstance(value, str):
        return value.replace('/srv/luma', str(root))
    if isinstance(value, list):
        return [remap(v, root) for v in value]
    if isinstance(value, dict):
        return {k: remap(v, root) for k, v in value.items()}
    return value


def restore(root, proof, token):
    root = new_root(root)
    started = time.monotonic()
    uri = urllib.parse.urlsplit(proof['object_uri'])
    name = uri.path.lstrip('/')
    query = urllib.parse.urlencode({'alt': 'media', 'generation': proof['generation'], 'ifGenerationMatch': proof['generation']})
    url = 'https://storage.googleapis.com/storage/v1/b/' + uri.netloc + '/o/' + urllib.parse.quote(name, safe='') + '?' + query
    request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token})
    with urllib.request.urlopen(request, timeout=120) as response:
        bundle = response.read(2**30 + 1)
    if len(bundle) > 2**30 or hashlib.sha256(bundle).hexdigest() != proof['sha256']:
        raise ValueError('Recovery generation checksum mismatch')
    (root / 'bundle.tar.gz').write_bytes(bundle)
    with tarfile.open(root / 'bundle.tar.gz', 'r:gz') as archive:
        if sum(m.size for m in archive.getmembers()) > 2**30:
            raise ValueError('Oversized snapshot')
        for m in archive.getmembers():
            if not (m.isfile() or m.isdir()) or not (root / m.name).resolve().is_relative_to(root):
                raise ValueError('Unsafe archive')
        archive.extractall(root, filter='data')
    snapshot = root / 'snapshot'
    captured = json.loads((snapshot / 'manifest.json').read_text())
    for path, expected in captured['files'].items():
        target = (snapshot / path).resolve()
        if not target.is_relative_to(snapshot) or sha(target) != expected:
            raise ValueError('Recovered file differs from snapshot')
    (root / 'app').mkdir()
    shutil.copy2(snapshot / 'app.db', root / 'app/app.db')
    assert inventory(root / 'app/app.db') == captured['sqlite']
    for directory in ('config', 'secrets'):
        shutil.copytree(snapshot / directory, root / directory)
    for parent in ('app', 'config', 'secrets'):
        for path in [root / parent, *(root / parent).rglob('*')]:
            os.chown(path, 1000, 1000)
    background = root / 'background'
    background.mkdir()
    shutil.copytree(snapshot / 'work', background / 'work')
    (background / 'logs').mkdir()
    (background / 'postgres').mkdir()
    for parent in ('work', 'logs'):
        for path in [background / parent, *(background / parent).rglob('*')]:
            os.chown(path, 1000, 0)
    for directory in ('https/data', 'https/config'):
        (root / directory).mkdir(parents=True)
    app = remap(json.loads((snapshot / 'application-compose.json').read_text()), root)
    airflow = remap(json.loads((snapshot / 'airflow-compose.json').read_text()), root)
    app['name'] = root.name + '-app'
    airflow['name'] = root.name + '-background'
    for config in (app, airflow):
        for network in config.get('networks', {}).values():
            network.clear()
            network['internal'] = True
        for service in config['services'].values():
            service.pop('ports', None)
            service.pop('container_name', None)
            service['restart'] = 'no'
            service['pull_policy'] = 'never'
    site = app['services']['https']['environment']['LUMA_SITE']
    proxy_networks = app['services']['https']['networks']
    app['services']['https']['networks'] = {name: {'aliases': [site]} for name in proxy_networks}
    # Data/config remain exact except for this isolated proxy's test TLS policy.
    caddy = root / 'config/Caddyfile'
    caddy.write_text(caddy.read_text().replace('{$LUMA_SITE} {', '{$LUMA_SITE} {\n\ttls internal'))
    os.chown(caddy, 1000, 1000)
    write(root / 'compose.json', app)
    write(background / 'compose.json', airflow)
    app_cmd = ['docker', 'compose', '-f', str(root / 'compose.json')]
    bg_cmd = ['docker', 'compose', '-f', str(background / 'compose.json')]
    restored = Snapshot(root, background)
    try:
        command(*bg_cmd, 'up', '-d', '--no-build', '--wait', 'postgres')
        # The fresh Postgres starts with an empty airflow database.
        assert restored.sql("SELECT count(*) FROM pg_tables WHERE schemaname='public'") == '0'
        subprocess.run([*bg_cmd, 'exec', '-T', 'postgres', 'pg_restore', '-U', 'airflow', '-d', 'airflow',
                        '--exit-on-error', '--no-owner'], input=(snapshot / 'airflow.dump').read_bytes(),
                       check=True, capture_output=True, timeout=180)
        assert restored.postgres_inventory() == captured['postgres']
        dag_sql = "SELECT coalesce(json_agg(t ORDER BY dag_id,run_id)::text,'[]') FROM (SELECT dag_id,run_id,state FROM dag_run) t"
        task_sql = "SELECT coalesce(json_agg(t ORDER BY dag_id,run_id,task_id,map_index)::text,'[]') FROM (SELECT dag_id,run_id,task_id,map_index,state,try_number FROM task_instance) t"
        runs, tasks = restored.sql(dag_sql), restored.sql(task_sql)
        command(*bg_cmd, 'up', '-d', '--no-build', '--wait', '--wait-timeout', '240')
        command(*app_cmd, 'up', '-d', '--no-build', '--wait', '--wait-timeout', '180')
        services = {}
        for prefix, cmd in (('app', app_cmd), ('background', bg_cmd)):
            ids = command(*cmd, 'ps', '-q').split()
            for container in json.loads(command('docker', 'inspect', *ids)):
                service = container['Config']['Labels']['com.docker.compose.service']
                state = container['State']
                assert state['Running'] and state.get('Health', {}).get('Status', 'healthy') == 'healthy'
                assert not container['HostConfig']['PortBindings']
                services[service] = {'running': True, 'health': state.get('Health', {}).get('Status', 'no_healthcheck'),
                                     'image': container['Image']}
        assert len(services) == 7
        assert restored.sql(dag_sql) == runs and restored.sql(task_sql) == tasks
        assert inventory(root / 'app/app.db') == captured['sqlite']
        # Application checks use the service's real config but never call inference.
        check = """import json,urllib.request,urllib.error
r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/ready'))
assert r['manual'] and r['inference']['status']=='ready'
checks=[]
for path,status in [('/health',200),('/assistant/api/me',401),('/assistant/api/resources',401)]:
 try:
  result=urllib.request.urlopen('http://127.0.0.1:8000'+path); actual=result.status
 except urllib.error.HTTPError as e: actual=e.code
 assert actual==status
 checks.append({'path':path,'status':actual})
print(json.dumps({'readiness':r,'checks':checks}))
"""
        app_check = json.loads(command(*app_cmd, 'exec', '-T', 'assistant', 'python', '-c', check))
        ca = (root / 'https/data/caddy/pki/authorities/local/root.crt').read_text()
        tls_code = """import json,sys,ssl,urllib.request
x=json.load(sys.stdin)
context=ssl.create_default_context(cadata=x['ca'])
for path in ('/health','/ready'):
 with urllib.request.urlopen('https://'+x['site']+path,context=context,timeout=10) as r:
  assert r.status==200
print(json.dumps({'proxy_https_ready':True,'certificate_chain_and_hostname_verified':True,'ca':'isolated internal test CA'}))
"""
        proxy_check = json.loads(command(*app_cmd, 'exec', '-T', 'assistant', 'python', '-c', tls_code,
                                       input=json.dumps({'ca': ca, 'site': site})))
        elapsed = time.monotonic() - started
        assert elapsed <= 1800, 'Predeclared RTO target exceeded'
        report = {'schema': 'luma-new-container-recovery-v1', 'status': 'passed',
                  'observed_at': datetime.now(UTC).isoformat(), 'source': proof,
                  'snapshot_captured_at': captured['captured_at'],
                  'recovery_seconds': elapsed, 'rto_target_seconds': 1800,
                  'sqlite_tables': len(captured['sqlite']), 'postgres_tables': len(captured['postgres']),
                  'verified_snapshot_files': len(captured['files']), 'services': services,
                  'application_checks': app_check, 'proxy_checks': proxy_check,
                  'dag_runs_unchanged': True, 'task_instances_unchanged': True,
                  'production_data_modified': False, 'external_networks': False, 'public_ports': False,
                  'limits': ['New containers and empty databases on existing VM; cached tested images',
                             'Internal test TLS; public certificate and OAuth checked separately',
                             'No inference, new VM provisioning or abrupt host power loss',
                             'Recovery point equals the selected snapshot; no daily RPO promise without daily backups']}
        write(root / 'report.json', report)
        return report
    finally:
        command(*app_cmd, 'down', '--timeout', '20')
        command(*bg_cmd, 'down', '--timeout', '30')


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--generation-proof', required=True, type=Path)
    args = p.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        raise ValueError('Short-lived operator token required on stdin')
    print(json.dumps(restore(args.root, json.loads(args.generation_proof.read_text()), token), indent=2))
