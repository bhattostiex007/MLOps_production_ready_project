#!/usr/bin/env bash
set -euo pipefail

# The runner service may have started before the account joined the docker group.
engine=$(command -v docker)
if "$engine" version >/dev/null 2>&1; then
    echo "Runner already has Docker access."
    exit 0
fi

bin=$(mktemp -d "$RUNNER_TEMP/visa-bin.XXXXXX")
if id -nG "$(id -un)" | grep -qw docker && sg docker -c 'docker version' >/dev/null; then
    echo "Using the runner account's existing docker group membership."
    cat > "$bin/docker" <<'EOF'
#!/usr/bin/env bash
printf -v command '%q ' "$VISA_DOCKER" "$@"
exec sg docker -c "$command"
EOF
elif sudo -n -g docker "$engine" version >/dev/null 2>&1; then
    echo "Using the docker group for this job under the existing sudo policy."
    cat > "$bin/docker" <<'EOF'
#!/usr/bin/env bash
exec sudo -n -g docker --preserve-env=AWS_ACCESS_KEY_ID,AWS_SECRET_ACCESS_KEY,AWS_SESSION_TOKEN,AWS_DEFAULT_REGION \
    "$VISA_DOCKER" --config "$DOCKER_CONFIG" "$@"
EOF
else
    echo "::error::The EC2 runner account needs Docker access. Check its group membership and restart the runner service."
    exit 1
fi

chmod 700 "$bin/docker"
export VISA_DOCKER="$engine"
"$bin/docker" version >/dev/null
echo "VISA_DOCKER=$engine" >> "$GITHUB_ENV"
echo "$bin" >> "$GITHUB_PATH"
