"""Offline checks for EC2 deployment command construction and status handling."""

import base64
import json
import os
import shlex
import subprocess
import unittest
from unittest.mock import patch

from deployment.aws import send_deployment as deploy

REGION = "ap-southeast-1"
INSTANCE = "i-0123456789abcdef0"
SHA = "a" * 40
REGISTRY = "668867049482.dkr.ecr.ap-southeast-1.amazonaws.com"
BACKEND = f"{REGISTRY}/finsafe-backend@sha256:" + "b" * 64
FRONTEND = f"{REGISTRY}/finsafe-frontend@sha256:" + "c" * 64


def response(data=None, *, error=""):
    return subprocess.CompletedProcess(
        args=["aws"], returncode=int(bool(error)),
        stdout=json.dumps(data or {}), stderr=error,
    )


class TestAwsDeployment(unittest.TestCase):
    def setUp(self):
        values = {
            "AWS_REGION": REGION,
            "EC2_INSTANCE_ID": INSTANCE,
            "GITHUB_SHA": SHA,
            "GITHUB_RUN_ID": "123",
            "GITHUB_RUN_ATTEMPT": "1",
            "FINSAFE_BACKEND_IMAGE": BACKEND,
            "FINSAFE_FRONTEND_IMAGE": FRONTEND,
        }
        environment = patch.dict(os.environ, values)
        environment.start()
        self.addCleanup(environment.stop)

    def test_payload_contains_exact_reviewed_files(self):
        data = deploy.payload(REGION, INSTANCE, SHA + "-123-1", BACKEND, FRONTEND)
        self.assertEqual(data["InstanceIds"], [INSTANCE])
        self.assertEqual(data["DocumentName"], "AWS-RunShellScript")
        commands = data["Parameters"]["commands"]
        for index, path in enumerate(
            [deploy.ROOT / "deploy.sh", deploy.ROOT / "compose.yaml",
             deploy.ROOT.parent / "container_smoke.py"], start=4,
        ):
            self.assertEqual(base64.b64decode(commands[index].split()[2]), path.read_bytes())
        self.assertEqual(
            shlex.split(commands[-1]),
            ["bash", "$bundle/deploy.sh", "$bundle", SHA + "-123-1",
             REGION, "668867049482", BACKEND, FRONTEND],
        )

    def test_rejects_mutable_tag_before_aws_call(self):
        with (
            patch.dict(os.environ, {"FINSAFE_BACKEND_IMAGE": f"{REGISTRY}/finsafe-backend:latest"}),
            patch.object(deploy, "aws") as aws,
            self.assertRaisesRegex(SystemExit, "FINSAFE_BACKEND_IMAGE"),
        ):
            deploy.main()
        aws.assert_not_called()

    def test_rejects_unapproved_image_references_before_aws_call(self):
        for name, value in [
            ("FINSAFE_BACKEND_IMAGE", BACKEND.replace("668867049482", "111111111111")),
            ("FINSAFE_BACKEND_IMAGE", BACKEND.replace(REGION, "us-east-1")),
            ("FINSAFE_BACKEND_IMAGE", BACKEND.replace(REGISTRY, "ghcr.io/example")),
            ("FINSAFE_BACKEND_IMAGE", FRONTEND),
            ("FINSAFE_FRONTEND_IMAGE", BACKEND),
            ("FINSAFE_FRONTEND_IMAGE", FRONTEND[:-1]),
            ("FINSAFE_FRONTEND_IMAGE", f"{REGISTRY}/finsafe-frontend:latest"),
        ]:
            with (
                self.subTest(name=name, value=value),
                patch.dict(os.environ, {name: value}),
                patch.object(deploy, "aws") as aws,
                self.assertRaisesRegex(SystemExit, name),
            ):
                deploy.main()
            aws.assert_not_called()

    def test_waits_for_eventual_consistency_and_completion(self):
        replies = [
            response({"Command": {"CommandId": "test-id"}}),
            response(error="InvocationDoesNotExist"),
            response({"Status": "InProgress"}),
            response({"Status": "Success", "ResponseCode": 0}),
        ]
        with patch.object(deploy, "aws", side_effect=replies) as aws, patch.object(deploy.time, "sleep"):
            deploy.main()
        self.assertEqual(aws.call_count, 4)

    def test_remote_failure_fails_workflow(self):
        for status, code in [("Failed", 1), ("TimedOut", 1), ("Success", 2)]:
            replies = [
                response({"Command": {"CommandId": "test-id"}}),
                response({"Status": status, "ResponseCode": code}),
            ]
            with (
                self.subTest(status=status, code=code),
                patch.object(deploy, "aws", side_effect=replies),
                self.assertRaisesRegex(SystemExit, "did not complete successfully"),
            ):
                deploy.main()
