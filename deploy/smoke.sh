#!/usr/bin/env bash
set -euo pipefail
url=${1:?Provide the base URL}
for attempt in {1..30}; do
    if curl -fs --max-time 3 "$url/healthz" >/dev/null; then break; fi
    if [[ $attempt == 30 ]]; then echo "Health check timed out" >&2; exit 1; fi
    sleep 2
done
page=$(curl -fsS --max-time 10 "$url/")
grep -q 'id="case-form"' <<< "$page"
grep -q 'action="/#result"' <<< "$page"
for asset in style.css form.js bay.svg; do
    curl -fsS --max-time 10 "$url/static/$asset" >/dev/null
done
echo "Health endpoint, form and assets passed."

if [[ ${2:-} == predict ]]; then
    result=$(curl -fsS --max-time 30 "$url/" \
        --data "continent=Asia&has_job_experience=Y&requires_job_training=N" \
        --data-urlencode "education_of_employee=Master's" \
        --data "no_of_employees=500&company_age=21&region_of_employment=West" \
        --data "prevailing_wage=72125.50&unit_of_wage=Year&full_time_position=Y")
    grep -Eq '>(Certified|Denied)</output>' <<< "$result"
    echo "Sample prediction passed."
fi
