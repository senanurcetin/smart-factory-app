# BigQuery setup for the manual load (owner steps)

Target (owner's choice, 2026-12-21, #64): project **`workintech-working`**,
location **`EU`**, the same location as most datasets already in that project.
The workflow `.github/workflows/bigquery-load-manual.yml` signs in without a
key, through the workload identity pool that already exists in this project
(pool `nexus-gha`, provider `nexus-github-main`, project number
`566421350777`). Until now that provider only admits the
`nexus-commerce-intelligence` repository and only a read-only account.

The new loader account gets the least access that works:

- `roles/bigquery.jobUser` on the project, to run load and query jobs;
- `roles/bigquery.dataEditor` on the two Smart Factory datasets only, so it
  cannot read or change the other datasets in the project.

The existing `nexus-bq-readonly` account and the Commerce repository's access
stay as they are.

## 1. Run in Cloud Shell (signed in as the project owner)

Open <https://console.cloud.google.com/?project=workintech-working>, start
Cloud Shell and paste:

```bash
PROJECT_ID=workintech-working
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
SA=smart-factory-loader@$PROJECT_ID.iam.gserviceaccount.com
gcloud config set project "$PROJECT_ID"

# 0. Show the provider's current rule. Expected (Oct 2026 notes):
#    assertion.repository_id=='1217831974' && assertion.ref=='refs/heads/main' && assertion.event_name=='workflow_dispatch'
#    If it is different, stop here and send what it prints.
gcloud iam workload-identity-pools providers describe nexus-github-main \
  --location=global --workload-identity-pool=nexus-gha \
  --format='value(attributeCondition,attributeMapping)'

# 1. Let the Smart Factory repo (id 1130058386) use the existing provider too.
#    The Commerce repo (1217831974) keeps working; main branch and manual runs only.
gcloud iam workload-identity-pools providers update-oidc nexus-github-main \
  --location=global --workload-identity-pool=nexus-gha \
  --attribute-condition="assertion.repository_id in ['1217831974', '1130058386'] && assertion.ref == 'refs/heads/main' && assertion.event_name == 'workflow_dispatch'"

# 2. Two empty datasets in EU.
bq --location=EU mk --dataset "$PROJECT_ID:smart_factory_raw"
bq --location=EU mk --dataset "$PROJECT_ID:smart_factory_mart"

# 3. A loader account that can write only to those two datasets.
gcloud iam service-accounts create smart-factory-loader \
  --display-name="Smart Factory BigQuery loader (GitHub Actions)"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$SA" --role="roles/bigquery.jobUser" --condition=None
bq query --location=EU --use_legacy_sql=false "
GRANT \`roles/bigquery.dataEditor\` ON SCHEMA \`$PROJECT_ID.smart_factory_raw\` TO 'serviceAccount:$SA';
GRANT \`roles/bigquery.dataEditor\` ON SCHEMA \`$PROJECT_ID.smart_factory_mart\` TO 'serviceAccount:$SA';"

# 4. Let only the Smart Factory repo act as that account.
gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/nexus-gha/attribute.repository_id/1130058386"
```

If any command fails, stop and send the error message; the later steps
depend on the earlier ones.

## 2. Budget alert

The BigQuery free tier is not a spending cap. In **Billing > Budgets &
alerts**, check that `workintech-working` has a budget with email alerts
(for example 1 USD at 50%, 90% and 100%). The workflow also caps every query
at 1 GiB billed; the AI4I load itself is a few MB.

## 3. Run

**Actions > BigQuery load (manual) > Run workflow** on `main`:

1. `dry-run` first. It downloads the AI4I archive, checks it against the
   pinned SHA-256, stages and checks the rows offline, signs in and confirms
   the datasets exist in `EU`. It writes nothing.
2. `load` only after a green dry run. It creates the planned tables and
   views, then appends the 10,000 AI4I rows once. Running `load` again for
   the same source file is refused.

NASA C-MAPSS FD001 is not loaded yet: its official download link returns
HTTP 403 (#63).

The owner planned (October 2026) to move data from `workintech-working` to
`data-analiz-490513` and close this project. If that happens, the two
Smart Factory datasets move with the rest, and the workflow's `GCP_PROJECT`
and identity values change in one place.

## Undo

```bash
bq rm -r -f -d workintech-working:smart_factory_mart
bq rm -r -f -d workintech-working:smart_factory_raw
gcloud iam service-accounts delete smart-factory-loader@workintech-working.iam.gserviceaccount.com
gcloud iam workload-identity-pools providers update-oidc nexus-github-main \
  --location=global --workload-identity-pool=nexus-gha \
  --attribute-condition="assertion.repository_id == '1217831974' && assertion.ref == 'refs/heads/main' && assertion.event_name == 'workflow_dispatch'"
```
