# Opt-in movement collection

Production collection is disabled until a Worker URL is set in `docs/collection-config.js`.
The static game only needs that public URL. Never add credentials to the site.

## Local test

Use Node 22.19+ or Node 24. From the repository root serve the game with
`python -m http.server 18761 --bind 127.0.0.1 --directory docs`. In another terminal run

```sh
cd collection
npm ci
npm test
npm run dev -- --local --ip 127.0.0.1 --port 8787 --var GAME_ORIGIN:http://127.0.0.1:18761
```

Open [the local test page](http://127.0.0.1:18761/?collection=local). Only this loopback origin can
use the local override. Wrangler simulates storage in ignored `.wrangler/`. The game disables sharing
for scripted autotests. Keep synthetic tests out of the production dataset.

1. Leave sharing unchecked. Finishing a case should cause no request to the Worker.
2. Check **Share gameplay to improve AI agents** in Settings. Start a new case, take a step and
   start another case. Expect a POST with a 204 response. Also try a completed game.
3. Disconnect after loading the page. Play a case. The pending count should drain on reconnect.
4. Repeat offline and uncheck sharing. The queue should clear without uploading.

## Deployment

Use a Cloudflare account with R2 enabled. Verify the game origin in `wrangler.jsonc` (scheme and
host only). Use rate limit namespace IDs unique to the account. From the repository root run

```sh
cd collection
npm ci
npx wrangler login
npx wrangler whoami
npx wrangler r2 bucket create anomaly-movements
npx wrangler deploy --dry-run
npx wrangler deploy
```

On older Node 22 installations replace `npx wrangler` with
`npx --yes --package=node@22 -- node node_modules/wrangler/bin/wrangler.js`.
Skip bucket creation if reusing a dedicated bucket. Keep public access and custom bucket domains
disabled. No bucket CORS setting is needed. Copy the HTTPS Worker URL from deploy, append
`/v1/cases` and set it in `docs/collection-config.js`, for example

```js
export const endpoint = "https://anomaly-movements.YOUR-SUBDOMAIN.workers.dev/v1/cases";
```

Publish the static files together through GitHub Pages. Confirm opt-in, a 204 response and a private
object in R2 before inviting players. Set a retention policy and monitor usage and costs.

## Data and privacy

* Consent starts off and applies to new cases only. The random browser UUID is scoped to the site,
  endpoint and consent version. It links cases, so treat it as pseudonymous. Opting out clears the
  queue and stops future uploads. A request already in flight may have arrived. Existing uploads
  remain stored until removed by the operator. Re-enabling creates a new ID.
* The allowlist in `docs/movement.js` excludes tester names, device details, free text, wall-clock
  timestamps and notebook entries. The network provider processes IP addresses for delivery and
  throttling. The Worker does not write those addresses into R2.
* Objects use `v1/<participant UUID>/<independent case UUID>.json`. Array index gives tick order.
  Initial positions precede tick zero. Positions are post-action world cells, independent of display
  rotation. Times are elapsed milliseconds. Detector actions are [kind, argument]. Human Hider moves
  use simulator codes 0–8. Abandoned Detector cases have no Hider slot or mission. The map is the
  starting theme. modelTicks is the opponent training step. The compact record omits raw UI events.
* Cases without a tick are skipped. Page close queues synchronously when pagehide fires. An abrupt
  process kill may lose the current case. Pending uploads share the browser storage quota. Storage
  failure is reported in Settings. Delivery resumes on reconnect, timed retries or returning to
  the same site. Clear under local logs removes only raw playlogs. Turn off sharing to discard uploads.
* The Worker offers no read endpoint. It caps payloads at 64 KiB, checks fields and conditionally
  creates each object. [Rate limits](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/)
  are best effort per Cloudflare location, 60 POSTs/minute per IP and 12/minute per participant.
  Shared networks can hit limits. Origin headers and IDs can be spoofed. Consent flags are client
  assertions. Screen uploads for fabricated or impossible trajectories before training. See ../agents.md.

## Export

Create a [bucket-scoped R2 token](https://developers.cloudflare.com/r2/api/tokens/) with **Object Read only**
on anomaly-movements. Supply `CF_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` to Python
through the local environment. These S3 credentials are separate from Wrangler login.
From the repository root in your analysis environment run

```sh
python -m pip install boto3
python anomaly/scripts/download_movements.py
```

The [R2 S3 client](https://developers.cloudflare.com/r2/examples/aws/boto3/) pages through the v1 prefix.
The exporter checks the schema version, consent marker and object identity before writing JSON Lines
to `anomaly/runs/human/movements.jsonl` (gitignored). Failed or empty exports preserve any previous
file. Use `--out PATH` for another destination. No training runs automatically.
