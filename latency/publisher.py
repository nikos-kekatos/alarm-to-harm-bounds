#!/usr/bin/env python3
"""Wall-clock paced sample publisher.

target mode: replays trace/episodes.json as stream sid = 0 at 1/dt = 20 Hz.
  Schedule: WARM zero samples, then episodes chosen greedily (the target monitor
  with the fewest first violations so far goes next, round robin over its
  witnesses) until every monitor has >= --n first violations; RESET zero samples
  before each episode so every first violation follows a silent sample.
  Each published sample is logged as {seq, ep, idx, t_a} to --log, where t_a is
  time.time_ns() taken immediately before the publish call.
bg mode: --streams benign streams (sid 1..N) at 20 Hz each, values drawn
  uniformly inside +-40% of every alarm threshold; sent in batches every
  --batch-ms so that the streams' phases are spread over the period.

Transport: nats (core publish to lfc.s.<sid>) or fabric (MQTT QoS 1 to lfc/s/<sid>).
"""
import argparse
import asyncio
import json
import random
import time

DT = 0.05
WARM, RESET = 40, 2
ZERO = dict(f1="0.000000000000", ace1="0.000000000000", ptie="0.000000000000")


class Pub:
    async def open(self, a):
        self.mode = a.transport
        if self.mode == "nats":
            import nats
            self.nc = await nats.connect(a.nats)
        else:
            import paho.mqtt.client as mqtt
            self.mc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"lat-pub-{a.mode}")
            self.mc.max_inflight_messages_set(1000)
            self.mc.max_queued_messages_set(0)
            self.mc.connect(a.mqtt, 1883)
            self.mc.loop_start()

    async def send(self, sid, body):
        if self.mode == "nats":
            await self.nc.publish(f"lfc.s.{sid}", body.encode())
        else:
            self.mc.publish(f"lfc/s/{sid}", body, qos=1)

    async def close(self):
        if self.mode == "nats":
            await self.nc.flush(); await self.nc.close()
        else:
            time.sleep(1.0); self.mc.loop_stop()


def schedule(eps, n):
    mons = list(eps[0]["first_violation"])
    by_t = {m: [e for e in eps if e["target"] == m] for m in mons}
    ptr = {m: 0 for m in mons}
    cnt = {m: 0 for m in mons}
    seq = []
    while min(cnt.values()) < n:
        m = min(mons, key=lambda k: cnt[k])
        e = by_t[m][ptr[m] % len(by_t[m])]; ptr[m] += 1
        seq.append(e)
        for k, v in e["first_violation"].items():
            cnt[k] += v is not None
    return seq, cnt


async def target(a, pub):
    E = json.load(open(a.trace))
    eps = E["episodes"]
    for i, e in enumerate(eps):
        e["id"] = i
    plan, cnt = schedule(eps, a.n)
    samples = [(-1, j, ZERO) for j in range(WARM)]
    for k, e in enumerate(plan):
        samples += [(-1, -1, ZERO)] * RESET
        samples += [((k, e["id"]), j, s) for j, s in enumerate(e["samples"])]
    samples += [(-1, -1, ZERO)] * 20
    print(f"plan: {len(plan)} episodes, {len(samples)} samples ({len(samples) * DT:.0f} s), "
          f"first violations per monitor {cnt}", flush=True)
    log = open(a.log, "w")
    t0 = time.monotonic() + 0.5
    for seq, (ep, idx, s) in enumerate(samples):
        delay = t0 + seq * DT - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        t_a = time.time_ns()
        await pub.send(0, f"0,{seq},{s['f1']},{s['ace1']},{s['ptie']},{t_a}")
        log.write(json.dumps(dict(seq=seq, ep=ep, idx=idx, t_a=t_a)) + "\n")
    log.close()


async def background(a, pub):
    rng = random.Random(1)
    th = dict(f1=0.05, ace1=0.05, ptie=0.02)
    per_batch = max(1, round(a.streams * a.batch_ms / 1000 / DT))
    t0 = time.monotonic()
    sid, k, sent = 1, 0, 0
    tend = t0 + a.duration
    stop = asyncio.Event()
    import signal
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    while time.monotonic() < tend and not stop.is_set():
        delay = t0 + k * a.batch_ms / 1000 - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        for _ in range(per_batch):
            v = {x: "%.12f" % rng.uniform(-0.4 * th[x], 0.4 * th[x]) for x in th}
            await pub.send(sid, f"{sid},{k},{v['f1']},{v['ace1']},{v['ptie']},{time.time_ns()}")
            sid = sid % a.streams + 1
            sent += 1
        k += 1
    el = time.monotonic() - t0
    print(json.dumps(dict(bg_sent=sent, seconds=round(el, 2), rate=round(sent / el, 1))), flush=True)


async def main(a):
    pub = Pub()
    await pub.open(a)
    if a.mode == "target":
        await target(a, pub)
    else:
        await background(a, pub)
    await pub.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["target", "bg"], default="target")
    ap.add_argument("--transport", choices=["nats", "fabric"], default="nats")
    ap.add_argument("--nats", default="nats://lat-nats:4222")
    ap.add_argument("--mqtt", default="lat-mqtt")
    ap.add_argument("--trace", default="/lat/trace/episodes.json")
    ap.add_argument("--log", default="/lat/runs/pub.jsonl")
    ap.add_argument("--n", type=int, default=210)
    ap.add_argument("--streams", type=int, default=100)
    ap.add_argument("--batch-ms", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=600.0)
    asyncio.run(main(ap.parse_args()))
