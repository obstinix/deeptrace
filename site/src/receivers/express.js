import { createHmac, timingSafeEqual } from "node:crypto";
import express from "express";

const app = express();
const secret = process.env.DEEPTRACE_WEBHOOK_SECRET;
const seen = new Set();

app.post("/hooks/deeptrace", express.raw({ type: "application/json" }), (request, response) => {
  const timestamp = request.get("X-DeepTrace-Timestamp") ?? "";
  const signature = Buffer.from(request.get("X-DeepTrace-Signature") ?? "");
  const expected = Buffer.from("sha256=" + createHmac("sha256", secret).update(`${timestamp}.`).update(request.body).digest("hex"));
  if (signature.length !== expected.length || !timingSafeEqual(signature, expected)) return response.status(401).send("wrong signature");
  if (Math.abs(Date.now() / 1000 - Number(timestamp)) > 300) return response.status(401).send("too old");

  const delivery = request.get("X-DeepTrace-Delivery");
  if (!seen.has(delivery)) {
    seen.add(delivery);
    const event = JSON.parse(request.body);
    console.log(event.type, event.data);
  }
  response.json({ received: true });
});

app.listen(Number(process.env.PORT ?? 9000));
