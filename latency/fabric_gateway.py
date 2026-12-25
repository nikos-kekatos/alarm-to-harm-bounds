#!/usr/bin/env python3
"""RV-Fabric gateway relay for the latency experiment.

MQTT (QoS 1, topic lfc/s/<sid>) -> durable outbox -> NATS JetStream (lfc.s.<sid>).
The outbox is DurableOutbox from the RV-Fabric gateway,
copied without the fault-injection hooks: per message (1) WAL append + fsync,
(2) JetStream publish awaiting the stream ack, (3) fsync'd confirmation cursor.
The L1/L2 classification of that gateway is specific to the IoT tool-call events
and is not applied: the LFC samples are relayed unchanged.
"""
import argparse
import asyncio
import os

import nats
import paho.mqtt.client as mqtt


class DurableOutbox:
    def __init__(self, wal_path):
        self.wal_path = wal_path
        self.cursor_path = wal_path + ".cursor"
        self.confirmed = 0
        self.wal = open(self.wal_path, "a")

    def _persist_cursor(self):
        with open(self.cursor_path, "w") as c:
            c.write(str(self.confirmed)); c.flush(); os.fsync(c.fileno())

    async def append_and_publish(self, js, subject, line):
        self.wal.write(line + "\n"); self.wal.flush(); os.fsync(self.wal.fileno())   # (1)
        await js.publish(subject, line.encode())                                     # (2)
        self.confirmed += 1                                                          # (3)
        self._persist_cursor()


async def main(a):
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()

    def on_message(client, userdata, msg):
        loop.call_soon_threadsafe(q.put_nowait, (msg.topic, msg.payload.decode()))

    nc = await nats.connect(a.nats)
    js = nc.jetstream()
    try:
        await js.add_stream(name="LFC", subjects=["lfc.s.>"])
    except Exception as e:
        print("add_stream", e, flush=True)
    mc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="lat-gw")
    mc.on_message = on_message
    mc.connect(a.mqtt, 1883)
    mc.subscribe("lfc/s/+", qos=1)
    mc.loop_start()
    ob = DurableOutbox(a.wal)
    print("READY gateway", flush=True)
    n = 0
    while True:
        topic, payload = await q.get()
        await ob.append_and_publish(js, "lfc.s." + topic.rsplit("/", 1)[1], payload)
        n += 1
        if n % 2000 == 0:
            print(f"relayed {n} qlen {q.qsize()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mqtt", default="lat-mqtt")
    ap.add_argument("--nats", default="nats://lat-nats:4222")
    ap.add_argument("--wal", default="/tmp/lat-gw-outbox.jsonl")
    asyncio.run(main(ap.parse_args()))
