"""Export private, opt-in R2 movement objects as one JSON Lines file."""
import argparse
import json
import os
import re
import tempfile
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "runs" / "human" / "movements.jsonl"
BUCKET = "anomaly-movements"


def export_cases(client, destination: Path, bucket=BUCKET):
    """Stream one object at a time. Never replace a good export with a partial one."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="v1/")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=destination.parent,
                                     delete=False) as output:
        temp = Path(output.name)
        try:
            for page in pages:
                for item in page.get("Contents", []):
                    key = item["Key"]
                    if not re.fullmatch(r"v1/[0-9a-f-]{36}/[0-9a-f-]{36}\.json", key):
                        raise ValueError(f"Unexpected key {key!r}")
                    body = client.get_object(Bucket=bucket, Key=key)["Body"]
                    try:
                        raw = body.read(65537)
                    finally:
                        body.close()
                    if len(raw) > 65536:
                        raise ValueError(f"Oversized object {key}")
                    case = json.loads(raw)
                    if (case.get("schema") != "anomaly.movement/1"
                            or case.get("consent") != "agent-improvement-v1"
                            or key != f"v1/{case.get('participant')}/{case.get('id')}.json"):
                        raise ValueError(f"Invalid consent or identity for {key}")
                    output.write(json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n")
                    count += 1
            output.close()
            if count:
                temp.replace(destination)
        finally:
            output.close()
            temp.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--bucket", default=BUCKET)
    args = parser.parse_args()
    account = os.getenv("CF_ACCOUNT_ID", "")
    if not re.fullmatch("[0-9a-f]{32}", account) or not all(
        os.getenv(k) for k in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    ):
        parser.error("Set CF_ACCOUNT_ID, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY (read-only).")
    import boto3
    client = boto3.client("s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
                          region_name="auto", aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                          aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
    count = export_cases(client, args.out, args.bucket)
    print(f"Wrote {count} cases to {args.out}" if count else "No cases. Existing export unchanged.")


if __name__ == "__main__":
    main()
