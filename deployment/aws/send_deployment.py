"""Submit a reviewed deployment bundle to SSM and wait for the result."""

import base64
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACCOUNT_ID = "668867049482"
REGISTRY = f"{ACCOUNT_ID}.dkr.ecr.ap-southeast-1.amazonaws.com"


def checked_env(name, pattern):
    value = os.environ.get(name, "")
    if not re.fullmatch(pattern, value):
        raise SystemExit(f"Invalid or missing {name}")
    return value


def aws(*args):
    return subprocess.run(
        ["aws", "ssm", *args, "--no-cli-pager", "--output", "json"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def payload(region, instance, release_id, backend, frontend):
    commands = [
        "set -eu",
        "umask 077",
        'bundle="$(mktemp -d)"',
        """trap 'rm -rf "$bundle"' EXIT""",
    ]
    for file in (ROOT / "deploy.sh", ROOT / "compose.yaml", ROOT.parent / "container_smoke.py"):
        encoded = base64.b64encode(file.read_bytes()).decode("ascii")
        commands.append(f'printf %s {shlex.quote(encoded)} | base64 -d > "$bundle/{file.name}"')
    arguments = shlex.join([release_id, region, ACCOUNT_ID, backend, frontend])
    commands.append(f'bash "$bundle/deploy.sh" "$bundle" {arguments}')
    return {
        "DocumentName": "AWS-RunShellScript",
        "InstanceIds": [instance],
        "TimeoutSeconds": 120,
        "Parameters": {"commands": commands, "executionTimeout": ["1800"]},
        "Comment": f"FinSafe deployment {release_id}",
    }


def main():
    region = checked_env("AWS_REGION", r"ap-southeast-1")
    instance = checked_env("EC2_INSTANCE_ID", r"i-[0-9a-f]{17}")
    sha = checked_env("GITHUB_SHA", r"[0-9a-f]{40}")
    run_id = checked_env("GITHUB_RUN_ID", r"[0-9]+")
    attempt = checked_env("GITHUB_RUN_ATTEMPT", r"[0-9]+")
    backend = checked_env(
        "FINSAFE_BACKEND_IMAGE",
        rf"{re.escape(REGISTRY)}/finsafe-backend@sha256:[0-9a-f]{{64}}",
    )
    frontend = checked_env(
        "FINSAFE_FRONTEND_IMAGE",
        rf"{re.escape(REGISTRY)}/finsafe-frontend@sha256:[0-9a-f]{{64}}",
    )
    data = payload(region, instance, f"{sha}-{run_id}-{attempt}", backend, frontend)
    response = aws("send-command", "--region", region, "--cli-input-json", json.dumps(data))
    if response.returncode:
        raise SystemExit(f"SSM send-command failed: {response.stderr.strip()}")
    command = json.loads(response.stdout)["Command"]["CommandId"]
    print(f"SSM command ID: {command}", flush=True)

    deadline = time.monotonic() + 1980
    pending = {"Pending", "InProgress", "Delayed", "Cancelling"}
    while time.monotonic() < deadline:
        response = aws(
            "get-command-invocation", "--region", region,
            "--command-id", command, "--instance-id", instance,
        )
        if response.returncode:
            if "InvocationDoesNotExist" not in response.stderr:
                raise SystemExit(f"SSM status query failed: {response.stderr.strip()}")
        else:
            result = json.loads(response.stdout)
            status = result["Status"]
            print(f"Deployment status: {status}", flush=True)
            if status not in pending:
                # Prefix remote output so it cannot become a workflow command.
                for key in ("StandardOutputContent", "StandardErrorContent"):
                    for line in result.get(key, "").splitlines():
                        print(f"SSM | {line}")
                if status != "Success" or result.get("ResponseCode") != 0:
                    raise SystemExit("EC2 deployment did not complete successfully")
                return
        time.sleep(15)
    raise SystemExit(f"SSM polling timed out; inspect command {command} before retrying")


if __name__ == "__main__":
    main()
