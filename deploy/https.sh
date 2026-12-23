#!/usr/bin/env bash
# Publish only the browser-facing routes over HTTPS. Keep certificates across releases.
set -euo pipefail
cd "$(dirname "$0")"
: "${PUBLIC_HOST:?Missing public hostname}"
[[ $PUBLIC_HOST =~ ^[a-z0-9.-]+$ ]] || exit 1
name=us-visa-https
image=us-visa-https:release
backup="$name-previous"
version=$({ cat https/Dockerfile https/Caddyfile; echo "$PUBLIC_HOST"; } | sha256sum | cut -d' ' -f1)

check_https() {
    curl --noproxy '*' -fs --max-time 5 --resolve "$PUBLIC_HOST:443:127.0.0.1" \
        "https://$PUBLIC_HOST/healthz" | grep -q '"ok"'
}

if docker container inspect "$backup" >/dev/null 2>&1; then
    echo "A previous proxy rollback needs attention." >&2
    exit 1
fi
old=$(docker container inspect -f '{{.Id}}' "$name" 2>/dev/null || true)
if [[ -n $old ]]; then
    owner=$(docker inspect -f '{{index .Config.Labels "visa.service"}}' "$old")
    [[ $owner == "$name" ]] || { echo "Proxy name already in use" >&2; exit 1; }
    current=$(docker inspect -f '{{index .Config.Labels "visa.config"}}' "$old")
    if [[ $current == "$version" ]]; then
        if [[ $(docker inspect -f '{{.State.Running}}' "$old") != true ]]; then docker start "$old"; fi
        for attempt in {1..15}; do
            if check_https; then exit 0; fi
            sleep 2
        done
        echo "Existing HTTPS proxy is not healthy" >&2
        exit 1
    fi
fi

docker build -t "$image" https
docker run --rm --network none -e "PUBLIC_HOST=$PUBLIC_HOST" "$image" caddy validate --config /etc/caddy/Caddyfile

rollback() {
    rc=$?
    trap - EXIT
    set +e
    if [[ -n ${candidate:-} ]]; then
        docker logs --tail 12 "$candidate"
        docker rm -f "$candidate"
    fi
    if [[ -n $old ]]; then
        docker rename "$backup" "$name"
        docker start "$old"
    fi
    exit "$rc"
}

candidate=$(docker create --name "$name-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" \
    --restart unless-stopped --network us-visa-web -p 443:443 \
    --label "visa.service=$name" --label "visa.config=$version" \
    --cap-drop ALL --cap-add NET_BIND_SERVICE --security-opt no-new-privileges \
    --read-only --tmpfs /config --tmpfs /tmp -v us-visa-tls:/data \
    -e "PUBLIC_HOST=$PUBLIC_HOST" "$image")
trap rollback EXIT
trap 'exit 130' INT TERM
if [[ -n $old ]]; then
    docker rename "$old" "$backup"
    docker stop "$old"
fi
docker rename "$candidate" "$name"
docker start "$candidate"

# Certificate issuance may take a minute. Require a trusted chain and the correct hostname.
for attempt in {1..60}; do
    if check_https; then
        trap - EXIT INT TERM
        if [[ -n $old ]]; then docker rm "$old"; fi
        echo "HTTPS ready at https://$PUBLIC_HOST/"
        exit 0
    fi
    sleep 3
done
echo "Could not verify HTTPS. Restoring the previous proxy." >&2
exit 1
