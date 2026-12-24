"""Cost-conservative deploy contract; never call real cloud APIs."""

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="POSIX Bash deployment mocks; run on Linux CI"
)

ROOT = Path(__file__).resolve().parents[1]


def test_public_deployment_defaults_to_tier1(tmp_path: Path) -> None:
    log = tmp_path / "calls"
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(
        "#!/usr/bin/env bash\n"
        'printf "gcloud %s\\n" "$*" >> "$CALL_LOG"\n'
        'case "$1 $2 $3" in\n'
        '  "run services list") echo phishnet-fetcher;;\n'
        '  "run services describe") echo https://example.invalid;;\n'
        '  "run services get-iam-policy") '
        '[[ "$*" == *allUsers* ]] && echo allUsers || true;;\n'
        "esac\n"
    )
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/usr/bin/env bash\nprintf "docker %s\\n" "$*" >> "$CALL_LOG"\n'
    )
    for executable in (gcloud, docker):
        executable.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALL_LOG": str(log),
    }
    env.pop("PHISHNET_TIER2_MODE", None)
    env.pop("GROQ_API_KEY", None)
    subprocess.run(["bash", "deploy/deploy_cloudrun.sh"], cwd=ROOT, env=env, check=True)
    calls = log.read_text()
    assert "PHISHNET_TIER2_MODE=disabled" in calls
    assert "backend/fetcher/Dockerfile" not in calls
    assert "GROQ_API_KEY" not in calls
    assert "secretmanager" not in calls
    assert "--cpu-throttling" in calls
    assert "--ingress=internal --invoker-iam-check" in calls
    assert "--member=allUsers --role=roles/run.invoker" in calls

    # Opting into a paid public deployment is rejected before any side effect.
    before = log.read_text()
    run = subprocess.run(
        ["bash", "deploy/deploy_cloudrun.sh"],
        cwd=ROOT,
        env={**env, "PHISHNET_TIER2_MODE": "live"},
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0
    assert log.read_text() == before


def test_capped_deploy_checks_auth_and_health_before_traffic(tmp_path: Path) -> None:
    log = tmp_path / "calls"
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(
        """#!/usr/bin/env bash
printf 'gcloud %s\n' "$*" >> "$CALL_LOG"
case "$1 $2 $3" in
  "storage buckets describe") exit 1;;
  "run services describe")
    if [[ "$*" == *phishnet-fetcher* ]]; then
      if [[ "$*" == *latestReadyRevisionName* ]]; then
        echo fetcher-v1
      else
        echo https://fetcher.run.app
      fi
    elif [[ "$*" == *--format=json* ]]; then
      echo '{"status":{"traffic":[{"tag":"capped-check","revisionName":"capped-v1","url":"https://check.run.app"}]}}'
    else
      echo https://serving.run.app
    fi;;
  "run services get-iam-policy") [[ "$*" == *allUsers* ]] && echo allUsers || true;;
esac
"""
    )
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/usr/bin/env bash\nprintf "docker %s\\n" "$*" >> "$CALL_LOG"\n'
    )
    curl = tmp_path / "curl"
    curl.write_text(
        """#!/usr/bin/env bash
printf 'curl %s\n' "$*" >> "$CALL_LOG"
if [[ "$*" == *fetcher.run.app* ]]; then
  echo "${FETCHER_CODE:-403}"
else
  printf '%s' '{"status":"ok","tier2_mode":"capped",'
  printf '%s\\n' '"tier2_daily_limit":200,"tier2_minute_limit":null}'
fi
"""
    )
    for executable in (gcloud, docker, curl):
        executable.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALL_LOG": str(log),
    }
    subprocess.run(
        ["bash", "deploy/enable_capped_tier2.sh"], cwd=ROOT, env=env, check=True
    )
    calls = log.read_text()
    assert "--member=allUsers --role=roles/run.invoker" in calls
    assert calls.index("remove-iam-policy-binding") < calls.index("--ingress=all")
    assert "--invoker-iam-check" in calls
    assert "--service-account=phishnet-serving-capped@" in calls
    assert "--service-account=phishnet-fetcher-isolated@" in calls
    assert "backend/fetcher/Dockerfile" in calls
    assert "projects get-iam-policy" in calls
    assert "PHISHNET_FETCHER_RENDER=0" in calls
    assert "PHISHNET_TIER2_MODE=capped" in calls
    assert "PHISHNET_TIER2_MODE=live" not in calls
    assert calls.index("--no-traffic") < calls.index("curl --fail")
    assert calls.index("curl --fail") < calls.index(
        "services update-traffic phishnet-serving"
    )
    assert "--to-revisions=capped-v1=100" in calls
    log.write_text("")
    result = subprocess.run(
        ["bash", "deploy/enable_capped_tier2.sh"],
        cwd=ROOT,
        env={**env, "FETCHER_CODE": "200"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "services update-traffic phishnet-serving" not in log.read_text()
    assert "run deploy phishnet-serving" not in log.read_text()
