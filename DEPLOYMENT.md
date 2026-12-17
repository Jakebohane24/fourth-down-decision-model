# Website deployment

Hosting configuration

- Vercel hosts the Next.js site from `web/`.
- Render builds the root `Dockerfile` and hosts FastAPI.
- Compact read-only SQLite files and trained model artifacts ship inside the
  API image. The full research database is never deployed.

## Build the public databases

```bash
python -m scripts.build_deployment_databases \
  /path/to/nfl.db
```

Run the test suite and web build before publishing:

```bash
pytest -q
cd web && npm run build
```

## Render API

Create a Render Blueprint from the GitHub repository. Render reads
`render.yaml` and builds the root `Dockerfile`.

Set this environment variable after the Vercel URL is known:

```text
CORS_ORIGINS=https://YOUR-SITE.vercel.app
```

Verify the deployed API at:

```text
https://YOUR-RENDER-SERVICE.onrender.com/health
https://YOUR-RENDER-SERVICE.onrender.com/docs
```

## Vercel site

Import the same GitHub repository and configure:

- Root Directory: `web`
- Framework Preset: Next.js
- Environment variable: `NEXT_PUBLIC_API_BASE_URL`
- Value: the Render API URL without a trailing slash

Deploy again after adding the environment variable. Then place the final
Vercel domain in Render's `CORS_ORIGINS` and redeploy the API.

## Important update rule

Whenever model behavior or the historical prediction index changes, rebuild
the two deployment databases and commit the updated production artifacts and
deployment SQLite files before redeploying.
