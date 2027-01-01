import hashlib
import hmac
import os
import time

from fastapi import FastAPI, HTTPException, Request

app = FastAPI()
SECRET = os.environ["DEEPTRACE_WEBHOOK_SECRET"]
seen = set()


@app.post("/hooks/deeptrace")
async def receive(request: Request):
    body = await request.body()
    timestamp = request.headers.get("X-DeepTrace-Timestamp", "")
    signature = request.headers.get("X-DeepTrace-Signature", "")
    expected = "sha256=" + hmac.new(SECRET.encode(), f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        raise HTTPException(401, "wrong signature")
    if abs(time.time() - int(timestamp)) > 300:
        raise HTTPException(401, "too old")

    delivery = request.headers["X-DeepTrace-Delivery"]
    if delivery not in seen:
        seen.add(delivery)
        event = await request.json()
        print(event["type"], event["data"])
    return {"received": True}
