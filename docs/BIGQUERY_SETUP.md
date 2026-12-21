# BigQuery setup for the manual load (owner steps)

Target chosen on 2026-12-21 (#64): project **`data-analiz-490513`**, location **`EU`**.
The workflow `.github/workflows/bigquery-load-manual.yml` uses keyless GitHub
OIDC sign-in. No service-account key is created or stored.

The loader gets the least access that works:

- `roles/bigquery.jobUser` on the project, to run load and query jobs;
- `roles/bigquery.dataEditor` on the two Smart Factory datasets only, not on
  the rest of the project.

## 1. Run in Cloud Shell (signed in as the project owner)

Open <https://console.cloud.google.com/?project=data-analiz-490513>, start
Cloud Shell and paste:

```bash
PROJECT_ID=data-analiz-490513
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
REPO=senanurcetin/smart-factory-app
SA=smart-factory-loader@$PROJECT_ID.iam.gserviceaccount.com

gcloud config set project "$PROJECT_ID"
gcloud services enable bigquery.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com

# Datasets, created up front so the loader never needs project-wide create rights.
bq --location=EU mk --dataset "$PROJECT_ID:smart_factory_raw"
bq --location=EU mk --dataset "$PROJECT_ID:smart_factory_mart"

# Service account the workflow acts as.
gcloud iam service-accounts create smart-factory-loader \
  --display-name="Smart Factory BigQuery loader (GitHub Actions)"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$SA" --role="roles/bigquery.jobUser" --condition=None
for DS in smart_factory_raw smart_factory_mart; do
  bq add-iam-policy-binding --member="serviceAccount:$SA" \
    --role="roles/bigquery.dataEditor" "$PROJECT_ID:$DS"
done

# Keyless sign-in, limited to this one repository.
gcloud iam workload-identity-pools create github \
  --location=global --display-name="GitHub Actions"
gcloud iam workload-identity-pools providers create-oidc smart-factory \
  --location=global --workload-identity-pool=github \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository=='$REPO'"
gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"

echo "GCP_WORKLOAD_IDENTITY_PROVIDER=projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/smart-factory"
echo "GCP_SERVICE_ACCOUNT=$SA"
```

The last two lines print the two values the workflow needs. They are
identifiers, not secrets.

## 2. Add a budget alert

The BigQuery free tier is not a spending cap. In the console open
**Billing > Budgets & alerts > Create budget**, scope it to
`data-analiz-490513`, set the amount to the smallest you are comfortable
with (for example 1 USD), and keep the 50%, 90% and 100% email alerts.
The workflow also caps every query at 1 GiB billed.

## 3. Repository variables

In GitHub: **Settings > Secrets and variables > Actions > Variables**, add
`GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT` with the printed
values.

## 4. Run

**Actions > BigQuery load (manual) > Run workflow**:

1. `dry-run` first. It downloads the AI4I archive, checks it against the
   pinned SHA-256, stages and checks the rows offline, signs in and confirms
   the datasets exist in `EU`. It writes nothing.
2. `load` only after a green dry run. It creates the planned tables and
   views, then appends the 10,000 AI4I rows once. Running `load` again for
   the same source file is refused.

NASA C-MAPSS FD001 is not loaded yet: its official download link returns
HTTP 403 (#63).

## Undo

```bash
bq rm -r -f -d data-analiz-490513:smart_factory_mart
bq rm -r -f -d data-analiz-490513:smart_factory_raw
gcloud iam service-accounts delete smart-factory-loader@data-analiz-490513.iam.gserviceaccount.com
gcloud iam workload-identity-pools delete github --location=global
```
