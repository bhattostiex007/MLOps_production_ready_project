#!/usr/bin/env bash
# Run on the dedicated Linux EC2 runner after logging in to ECR.
set -euo pipefail
cd "$(dirname "$0")"
: "${REGISTRY:?}" "${ECR_REPO:?}" "${DIGEST:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"
[[ $DIGEST =~ ^sha256:[a-f0-9]{64}$ ]] || exit 1
repo=${ECR_REPO#"$REGISTRY/"}
image="$REGISTRY/$repo@$DIGEST"
app=us-visa-predictor
backup="$app-previous"
release="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
volume="$app-model-$release"
command -v curl >/dev/null

# Never take over an unrelated container or an unfinished rollback.
if docker container inspect "$backup" >/dev/null 2>&1; then
    echo "Previous rollback needs attention. Leaving both containers untouched." >&2
    exit 1
fi
old_id=$(docker container inspect -f '{{.Id}}' "$app" 2>/dev/null || true)
if [[ -n $old_id ]]; then
    owner=$(docker inspect -f '{{index .Config.Labels "visa.service"}}' "$old_id")
    [[ $owner == "$app" ]] || { echo "Container name already in use" >&2; exit 1; }
    old_volume=$(docker inspect -f '{{index .Config.Labels "visa.model"}}' "$old_id")
fi

docker pull "$image"
docker network inspect us-visa-web >/dev/null 2>&1 || docker network create us-visa-web
docker volume create --label "visa.service=$app" "$volume" >/dev/null
switching=false
rollback() {
    rc=$?
    trap - EXIT
    set +e
    if [[ $switching == true ]]; then
        current=$(docker container inspect -f '{{index .Config.Labels "visa.release"}}' "$app" 2>/dev/null)
        if [[ $current == "$release" ]]; then docker rm -f "$app"; fi
        if [[ -n $old_id ]]; then
            docker rename "$backup" "$app"
            docker start "$old_id"
            echo "Restarted previous release after deployment failure."
        fi
    fi
    docker volume rm "$volume" >/dev/null
    exit "$rc"
}
trap rollback EXIT
trap 'exit 130' INT TERM

# Pass any temporary signed link through stdin. It never enters the container config.
source_args=()
if [[ -z ${MODEL_DOWNLOAD_URL:-} ]]; then
    source_args=(-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN -e AWS_DEFAULT_REGION)
    if [[ ${old_volume:-} == "$app-model-"* ]]; then
        source_args+=(-v "$old_volume:/previous:ro")
    fi
fi
docker run --rm -i --entrypoint python "${source_args[@]}" \
    -v "$volume:/model" "$image" -c "$(cat fetch_model.py)" <<< "${MODEL_DOWNLOAD_URL:-}"
unset MODEL_DOWNLOAD_URL

if [[ -n $old_id ]]; then docker rename "$app" "$backup"; fi
switching=true
if [[ -n $old_id ]]; then docker stop -t 20 "$old_id"; fi
docker run -d --name "$app" --restart unless-stopped --network us-visa-web -p 127.0.0.1:8080:8080 \
    --label "visa.service=$app" --label "visa.release=$release" --label "visa.model=$volume" \
    --cap-drop ALL --security-opt no-new-privileges \
    -v "$volume:/model:ro" -e US_VISA_MODEL_FILE=/model/model.pkl \
    -e AWS_EC2_METADATA_DISABLED=true "$image"

# Verify the actual published port, template and model prediction.
bash smoke.sh http://127.0.0.1:8080 predict
bash https.sh
trap - EXIT INT TERM
echo "Verified release $release at https://$PUBLIC_HOST/"
if [[ -n $old_id ]]; then
    docker rm "$old_id"
    if [[ $old_volume == "$app-model-"* ]]; then docker volume rm "$old_volume"; fi
fi
