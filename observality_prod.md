# Production Observability Plan

Status: proposed, not implemented
Scope: `gateway/deploy/` and how the gateway's metrics stack should be deployed
across environments.

## 1. Current state

The gateway already emits a stable Prometheus contract at `GET /metrics`
(`gateway/app/observability/metrics.py`, enabled by `METRICS_ENABLED`).
The local stack in `gateway/deploy/` is wired for Docker Compose only:

| File | Role | Compose-specific assumption |
| --- | --- | --- |
| `deploy/prometheus/prometheus.yml` | Prometheus scrape config | Scrapes `app:8000` (Compose DNS) |
| `deploy/prometheus/alerts.yml` | Alert rules | Mounted at `/etc/prometheus/alerts.yml` |
| `deploy/grafana/dashboards/gateway.json` | Provisioned dashboard | Panels pin datasource uid `gateway-prometheus` |
| `deploy/grafana/provisioning/datasources/datasource.yml` | Prometheus datasource | `url: http://prometheus:9090` |
| `deploy/grafana/provisioning/dashboards/dashboard.yml` | Dashboard provider | Path `/var/lib/grafana/dashboards` |

`gateway/docker-compose.yml` mounts these files and binds Prometheus,
Grafana, Postgres and Redis to `127.0.0.1`. This is a good local/dev setup but
not portable as-is.

## 2. Problem

Trying to make one Prometheus/Grafana configuration work on every target fails
because these values are environment-specific:

- where the app instances are (single container, pods, serverless revisions),
- how Prometheus reaches them (pull, service discovery, push),
- where metrics are stored (local volume vs managed TSDB),
- how alerts are routed (Alertmanager vs managed alerting),
- how Grafana authenticates to Prometheus (plain HTTP vs TLS + auth).

## 3. Principle

Split observability into two layers:

1. **Stable telemetry contract** owned by the app:
   - metric names and bounded labels (`llm_*`),
   - `/metrics` in Prometheus text format,
   - optional OTLP export later.
2. **Thin per-target adapters** owned by deploy config:
   - scrape targets,
   - datasource URL,
   - storage,
   - alert routing.

Only the adapter changes per environment. Dashboards, alert expressions and
metric names do not.

## 4. Recommended architecture

```text
Gateway app  --/metrics (Prometheus format)-->  OpenTelemetry Collector / Grafana Alloy
             --(optional) OTLP-------------->  (scrape, batch, retry, auth, TLS)
                                                    |
                          +-------------------------+-------------------------+
                          v                         v                         v
                    Local Prometheus         Managed Prometheus         Vendor backend
                    + Grafana (dev)          (AMP, Mimir, GC)           (Datadog, etc.)
```

- The collector/agent is the only component that differs per target.
- It supports both pull (scrape `/metrics`) and push (OTLP), which covers VMs,
  Compose, Kubernetes, ECS, Cloud Run and Fly.io.
- The backend is just a URL plus credentials.
- Grafana dashboards and alert rules stay as files and can be provisioned or
  imported anywhere.

## 5. Phase 1 - make the current files portable (low effort)

### 5.1 Environment-driven datasource

`deploy/grafana/provisioning/datasources/datasource.yml`:

```yaml
apiVersion: 1

datasources:
  - name: Prometheus
    uid: gateway-prometheus
    type: prometheus
    access: proxy
    url: ${PROMETHEUS_URL}
    isDefault: true
    editable: false
```

Grafana interpolates `${VAR}` in provisioning files.

- Compose: `PROMETHEUS_URL=http://prometheus:9090`
- Kubernetes: the in-cluster Prometheus service
- Cloud Run / managed: the managed Prometheus URL (HTTPS + auth via
  `jsonData`/`secureJsonData` when needed)

### 5.2 File-based scrape targets

Prometheus does not expand environment variables inside `scrape_configs`, so
avoid templating the main config. Use file service discovery:

`deploy/prometheus/prometheus.yml`:

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
  external_labels:
    service: multi-modal-gateway

rule_files:
  - /etc/prometheus/rules/*.yml

scrape_configs:
  - job_name: gateway
    metrics_path: /metrics
    file_sd_configs:
      - files: ["/etc/prometheus/targets/*.json"]
```

`deploy/prometheus/targets/app.json` (Compose adapter):

```json
[
  {
    "targets": ["app:8000"],
    "labels": { "service": "gateway", "env": "local" }
  }
]
```

Kubernetes and vendor controllers write their own targets, or use a
`ServiceMonitor` and skip this file.

### 5.3 Split shared config from adapters

```text
gateway/deploy/
├── grafana/
│   ├── dashboards/gateway.json              # shared, portable
│   └── provisioning/                        # env-driven datasource/provider
├── prometheus/
│   ├── rules/alerts.yml                     # shared Prometheus rule format
│   └── targets/app.json                     # compose-only adapter
├── otel/collector.yaml                      # optional universal agent (phase 2)
├── compose/                                 # local/dev overlay
├── kubernetes/                              # ServiceMonitor + PrometheusRule wrappers
└── README.md                                # target matrix and required edits
```

Keep alert rules in plain Prometheus format. They are accepted by Prometheus,
Mimir, AMP, Grafana Cloud and VictoriaMetrics. Kubernetes wraps the same file
in a `PrometheusRule`; vendors get a one-time translation.

### 5.4 Make the dashboard datasource-agnostic

Every panel currently pins `"uid": "gateway-prometheus"`. Choose one:

- keep provisioning the same uid everywhere (simplest, works for most targets);
- add a `datasource` template variable and point panels at it (most portable
  for Grafana Cloud and vendor imports).

### 5.5 Protect `/metrics`

`/metrics` is currently unauthenticated on the app port. For public targets:

- expose metrics on a separate internal listener/port, or
- block the path at the ingress, or
- add an optional `METRICS_AUTH_TOKEN` bearer check.

Also keep Prometheus and Grafana off the public internet, behind a reverse
proxy with TLS, or behind private networking/VPN.

### 5.6 Alert routing and retention

- `alerts.yml` defines rules but no Alertmanager is configured, so nothing is
  delivered. Add Alertmanager for self-hosted targets, or use managed alerting.
- `PROMETHEUS_URL`/`ALERTMANAGER_URL` should come from the environment.
- Retention and storage are flags in `docker-compose.yml`
  (`--storage.tsdb.retention.time=15d`). On ephemeral instances this must move
  to a managed TSDB or a persistent disk.

### 5.7 Deployment README

Add `deploy/README.md` documenting the matrix below and the exact edits per
target.

## 6. Phase 2 - add a universal collector (optional)

Add `deploy/otel/collector.yaml` (OpenTelemetry Collector or Grafana Alloy)
with:

- a `prometheus` receiver scraping the app;
- an `otlp` receiver for push-based environments;
- a `prometheusremotewrite` exporter or vendor exporter pointed at
  `${PROMETHEUS_REMOTE_WRITE_URL}`.

Then:

- Compose: collector -> local Prometheus (or scrape directly, as today).
- Kubernetes: collector Deployment/DaemonSet -> managed or in-cluster
  Prometheus.
- Serverless: collector sidecar, or direct OTLP to the vendor.

The app stays platform-agnostic; it only sets `OTEL_EXPORTER_OTLP_ENDPOINT`
when push is enabled. Traces and logs can follow through the same collector.

## 7. Deployment target matrix

| Target | Prometheus target | Datasource URL | Storage | Alerts |
| --- | --- | --- | --- | --- |
| Single VM + Compose | `app:8000` via file SD | `http://prometheus:9090` | local volume | Prometheus + Alertmanager |
| VM without Docker | static/file SD per instance | `http://<host>:9090` | local disk/PVC | Prometheus + Alertmanager |
| Kubernetes | `ServiceMonitor` | in-cluster service | PVC or managed | `PrometheusRule` |
| ECS / Fargate | collector scrape or OTLP | managed URL | managed | vendor/managed |
| Cloud Run / Fly.io | collector or OTLP push | managed URL | managed | vendor/managed |
| Grafana Cloud | collector remote_write | GC Prometheus URL | managed | GC alerting |
| Multi-replica | scrape every instance, not the LB | same | same | same |

Notes:

- Scrape every replica individually. Scraping a load balancer returns one
  random pod's counters, and counters reset on restart.
- The dashboard's `sum(...)`/`rate(...)` queries already aggregate across
  instances, so panels keep working.
- Add an environment label (`env`, `region`) via `external_labels` or target
  labels if several deployments feed one backend.

## 8. What stays unchanged across targets

- `gateway/deploy/grafana/dashboards/gateway.json`
- `gateway/deploy/prometheus/rules/alerts.yml` (wrapped per target if needed)
- metric names and labels (`llm_requests_total`, `llm_request_duration_seconds_bucket`,
  `llm_tokens_total`, `llm_cost_usd_total`, `llm_fallbacks_total`,
  `llm_circuit_state`, `llm_rate_limit_denials_total`,
  `llm_rate_limit_degraded_total`, `llm_budget_denials_total`,
  `llm_budget_alerts_total`)
- the app's `/metrics` endpoint

Only targets, datasource URL, storage and alert routing vary.

## 9. Implementation checklist

- [ ] Add `${PROMETHEUS_URL}` to the Grafana datasource.
- [ ] Add `file_sd_configs` and `deploy/prometheus/targets/app.json`.
- [ ] Move `alerts.yml` to `deploy/prometheus/rules/` and mount the directory.
- [ ] Decide dashboard datasource strategy (fixed uid vs template variable).
- [ ] Add optional `METRICS_AUTH_TOKEN` and/or internal-only metrics listener.
- [ ] Add optional Alertmanager wiring via environment.
- [ ] Add `deploy/README.md` target matrix.
- [ ] Add `deploy/otel/collector.yaml` when a second target is needed.
- [ ] Validate: `docker compose config -q`, dashboard JSON parse, rule-file
      parse with `promtool check rules`.

## 10. Trade-offs

- A collector adds one moving part but removes per-target Prometheus config and
  gives vendor independence.
- Managed Prometheus costs money but removes storage/HA work and is the only
  sane fit for serverless and multi-region.
- Keeping alert rules in Prometheus format limits vendor-native feature use
  (for example, Datadog-specific anomaly monitors) but keeps the core rules
  portable.
- The dashboard JSON is portable, but datasource uids and label sets must match
  the backend. A datasource template variable avoids repeated edits.
