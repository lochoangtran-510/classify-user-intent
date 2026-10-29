"""Explicit operator setup for the Luma bucket and GitHub federation (no VM start).

Credentials come from the operator's gcloud config. No service-account key is created.
Use --plan to review the exact commands; --apply creates only the named pilot resources.
"""
import argparse
import json
import shlex
import subprocess
import urllib.request
from pathlib import Path


def commands(p):
    project, number = p["project"], p["project_number"]
    sa = f"luma-release@{project}.iam.gserviceaccount.com"
    pool = f"projects/{number}/locations/global/workloadIdentityPools/luma-github"
    owner, repository_name = p['repository'].split('/')
    subject = (f"repo:{owner}@{p['repository_owner_id']}/{repository_name}@{p['repository_id']}"
               ":environment:luma-pilot")
    condition = (f"assertion.repository_id=='{p['repository_id']}' && "
                 f"assertion.repository_owner_id=='{p['repository_owner_id']}' && "
                 f"assertion.ref=='{p['deploy_ref']}' && assertion.event_name=='workflow_dispatch' && "
                 f"assertion.workflow_ref=='{p['repository']}/{p['deploy_workflow']}@{p['deploy_ref']}' && "
                 f"assertion.sub=='{subject}'")
    member = f"principalSet://iam.googleapis.com/{pool}/attribute.repository_id/{p['repository_id']}"
    return [
        ["services", "enable", "iamcredentials.googleapis.com", "sts.googleapis.com", "iam.googleapis.com", "storage.googleapis.com", f"--project={project}"],
        ["storage", "buckets", "create", f"gs://{p['bucket']}", f"--project={project}", f"--location={p['region']}",
         "--default-storage-class=STANDARD", "--uniform-bucket-level-access", "--public-access-prevention",
         "--soft-delete-duration=7d", "--lifecycle-file=deploy/gcp/backup-lifecycle.json"],
        ["iam", "service-accounts", "create", "luma-release", f"--project={project}", "--display-name=Luma selected release"],
        ["iam", "workload-identity-pools", "create", "luma-github", f"--project={project}", "--location=global"],
        ["iam", "workload-identity-pools", "providers", "create-oidc", "selected-release", f"--project={project}",
         "--location=global", "--workload-identity-pool=luma-github", "--issuer-uri=https://token.actions.githubusercontent.com",
         "--attribute-mapping=google.subject=assertion.sub,attribute.repository_id=assertion.repository_id",
         "--attribute-condition=" + condition],
        ["iam", "service-accounts", "add-iam-policy-binding", sa, f"--project={project}",
         "--role=roles/iam.workloadIdentityUser", "--member=" + member],
        ["iam", "roles", "create", "lumaReleaseDeploy", f"--project={project}", "--file=deploy/gcp/deploy-role.yaml"],
        ["iam", "roles", "create", "lumaProjectLookup", f"--project={project}", "--file=deploy/gcp/project-reader-role.yaml"],
        ["compute", "instances", "add-iam-policy-binding", p["instance"], f"--project={project}", f"--zone={p['zone']}",
         "--member=serviceAccount:" + sa, f"--role=projects/{project}/roles/lumaReleaseDeploy"],
        ["projects", "add-iam-policy-binding", project, "--member=serviceAccount:" + sa,
         f"--role=projects/{project}/roles/lumaProjectLookup", "--condition=None"],
        ["storage", "buckets", "add-iam-policy-binding", f"gs://{p['bucket']}",
         "--member=serviceAccount:" + sa, "--role=roles/storage.objectCreator"],
        ["storage", "buckets", "add-iam-policy-binding", f"gs://{p['bucket']}",
         "--member=serviceAccount:" + sa, "--role=roles/storage.objectViewer"],
    ]


def bind_iap(p, gcloud):
    token = subprocess.run([gcloud, "auth", "print-access-token"], check=True, capture_output=True, text=True).stdout.strip()
    base = (f"https://iap.googleapis.com/v1/projects/{p['project_number']}/iap_tunnel/zones/"
            f"{p['zone']}/instances/{p['instance']}")
    def call(method, body):
        req = urllib.request.Request(base + ":" + method, data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    policy = call("getIamPolicy", {"options": {"requestedPolicyVersion": 3}})
    binding = {"role": "roles/iap.tunnelResourceAccessor",
               "members": [f"serviceAccount:luma-release@{p['project']}.iam.gserviceaccount.com"],
               "condition": {"title": "ssh-only", "expression": "destination.port == 22"}}
    policy["version"] = 3
    if binding not in policy.setdefault("bindings", []):
        policy["bindings"].append(binding)
        call("setIamPolicy", {"policy": policy})
    return {"instance": p["instance"], "port": 22, "status": "bound"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--gcloud", default="gcloud")
    parser.add_argument("--from-step", type=int, default=0,
                        help="Resume after inspecting partial setup; never silently ignore failed creation")
    args = parser.parse_args()
    policy = json.loads(Path("configs/gcp_pilot.json").read_text())
    for argv in commands(policy)[args.from_step:]:
        if args.plan:
            print(shlex.join([args.gcloud, *argv]))
        else:
            subprocess.run([args.gcloud, *argv, "--quiet"], check=True)
    if args.apply:
        print(json.dumps(bind_iap(policy, args.gcloud)))
    else:
        print("# Finally bind IAP on this instance only, destination.port == 22; preserve existing policy/etag")
