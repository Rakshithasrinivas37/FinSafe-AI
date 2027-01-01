#!/usr/bin/env bash
# Invoked as root by SSM Run Command, never with a token argument.
set -Eeuo pipefail
umask 077
[[ $EUID == 0 && $# == 6 ]]
bundle="$1"
release_id="$2"
region="$3"
account="$4"
backend="$5"
frontend="$6"
[[ "$release_id" =~ ^[0-9a-f]{40}-[0-9]+-[0-9]+$ ]]
[[ "$region" == ap-southeast-1 && "$account" == 668867049482 ]]
[[ "$backend" =~ ^668867049482\.dkr\.ecr\.ap-southeast-1\.amazonaws\.com/finsafe-backend@sha256:[0-9a-f]{64}$ ]]
[[ "$frontend" =~ ^668867049482\.dkr\.ecr\.ap-southeast-1\.amazonaws\.com/finsafe-frontend@sha256:[0-9a-f]{64}$ ]]
[[ "$(uname -m)" == x86_64 ]]
registry="$account.dkr.ecr.$region.amazonaws.com"

root=/opt/finsafe
install -d -m 0700 "$root" "$root/releases"
exec 9>"$root/deploy.lock"
flock -w 120 9
release="$root/releases/$release_id"
previous=""
if [[ -L "$root/current" ]]; then
    previous="$(readlink -f "$root/current")"
    [[ "$previous" == "$root/releases/"* && -f "$previous/release.env" ]]
fi

# Fresh Ubuntu instance bootstrap. Repeated deployments skip installed tools.
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 ]]
export DEBIAN_FRONTEND=noninteractive
export PATH="/snap/bin:$PATH"
packages=()
if ! command -v docker >/dev/null; then
    packages+=(docker.io)
fi
if ! docker compose version >/dev/null 2>&1; then
    packages+=(docker-compose-v2)
fi
if ! command -v aws >/dev/null && ! command -v snap >/dev/null; then
    packages+=(snapd)
fi
if ! command -v curl >/dev/null; then
    packages+=(curl)
fi
if (( ${#packages[@]} )); then
    apt-get -o DPkg::Lock::Timeout=120 update
    apt-get -o DPkg::Lock::Timeout=120 install -y --no-install-recommends "${packages[@]}"
fi
if ! command -v aws >/dev/null; then
    timeout 180 snap wait system seed.loaded
    snap install aws-cli --classic
fi
systemctl enable --now docker
docker compose version
aws --version
python3 --version

install -d -m 0700 "$release"
install -m 0600 "$bundle/compose.yaml" "$release/compose.yaml"
install -m 0600 "$bundle/container_smoke.py" "$release/container_smoke.py"
printf 'FINSAFE_BACKEND_IMAGE=%s\nFINSAFE_FRONTEND_IMAGE=%s\n' "$backend" "$frontend" > "$release/release.env"

compose() {
    local directory="$1"
    shift
    docker compose --project-name finsafe-ai --env-file "$directory/release.env" -f "$directory/compose.yaml" "$@"
}

smoke() {
    python3 "$1/container_smoke.py"
    curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8502/_stcore/health
    echo
}

# Credentials exist only in a temporary Docker config; never in Compose or logs.
export DOCKER_CONFIG="$(mktemp -d)"
activated=false
cleanup() {
    local result=$?
    trap - EXIT
    if (( result != 0 )) && [[ "$activated" == true ]]; then
        echo "Deployment failed; attempting rollback." >&2
        if [[ -n "$previous" ]]; then
            if compose "$previous" up -d --no-build --pull never --wait --wait-timeout 240 && smoke "$previous"; then
                echo "Previous release restored." >&2
            else
                echo "Rollback failed; operator intervention required." >&2
            fi
        else
            compose "$release" down || echo "Failed to stop initial release." >&2
        fi
    fi
    rm -rf "$DOCKER_CONFIG"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

aws ecr get-login-password --region "$region" --no-cli-pager |
    docker login "$registry" --username AWS --password-stdin
compose "$release" config --quiet
compose "$release" pull
# Do not touch the running release until the new images are downloaded.
activated=true
compose "$release" up -d --no-build --pull never --wait --wait-timeout 240
smoke "$release"

# Atomic pointer update only after all checks pass.
ln -sfn "$release" "$root/current.next"
mv -Tf "$root/current.next" "$root/current"
activated=false
echo "FinSafe deployment verified: $release_id"
