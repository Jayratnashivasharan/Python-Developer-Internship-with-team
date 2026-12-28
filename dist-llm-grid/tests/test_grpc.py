"""Tests for the master <-> worker gRPC channel, using a fake worker running inside the test.

No PyTorch model is needed: the fake worker just answers the same messages a real one would.
"""
import asyncio

import grpc
import pytest

from grid.master.worker_client import WorkerClient
from grid.proto import inference_pb2 as pb
from grid.proto import inference_pb2_grpc as pb_grpc


class FakeWorker(pb_grpc.WorkerServicer):
    def __init__(self, rank=0, delay=0.0):
        self.rank, self.delay, self.seen = rank, delay, []

    async def Health(self, request, context):
        return pb.HealthReply(ready=True, rank=self.rank, world_size=2, backend="gloo", device="cpu", free_kv_blocks=512)

    async def Step(self, request, context):
        self.seen.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        # a made-up "next token" for every sequence, in the same order as the request
        next_tokens = [(sum(s.token_ids) + s.start_pos) % 256 for s in request.seqs]
        return pb.StepReply(step_id=request.step_id, rank=self.rank, next_tokens=next_tokens,
                            compute_ms=1.0, comm_ms=0.5)


async def start_fake_worker(worker):
    server = grpc.aio.server()
    pb_grpc.add_WorkerServicer_to_server(worker, server)
    port = server.add_insecure_port("127.0.0.1:0")      # port 0 = let the operating system choose a free one
    await server.start()
    return server, f"127.0.0.1:{port}"


def two_sequences():
    return pb.StepRequest(step_id=7, seqs=[
        pb.SeqStep(seq_id=1, token_ids=[256, 10, 20], start_pos=0, block_table=[0, 1], temperature=0.0, top_k=0),
        pb.SeqStep(seq_id=2, token_ids=[99], start_pos=5, block_table=[4], temperature=0.8, top_k=40),
    ])


# ---------- messages ----------

def test_step_request_survives_serialisation():
    original = two_sequences()
    copy = pb.StepRequest.FromString(original.SerializeToString())
    assert copy == original
    assert list(copy.seqs[0].block_table) == [0, 1]
    assert copy.seqs[1].top_k == 40


# ---------- talking to a worker ----------

def test_health_reports_the_workers_details():
    async def scenario():
        server, addr = await start_fake_worker(FakeWorker(rank=0))
        client = WorkerClient(addr, expected_rank=0)
        try:
            rep = await client.wait_ready(timeout_s=5)
        finally:
            await client.close()
            await server.stop(None)
        return rep

    rep = asyncio.run(scenario())
    assert (rep.ready, rep.rank, rep.backend, rep.device, rep.free_kv_blocks) == (True, 0, "gloo", "cpu", 512)


def test_step_round_trip_keeps_order_and_delivers_every_field():
    worker = FakeWorker()

    async def scenario():
        server, addr = await start_fake_worker(worker)
        client = WorkerClient(addr, expected_rank=0)
        try:
            return await client.step(two_sequences(), timeout_s=5)
        finally:
            await client.close()
            await server.stop(None)

    reply = asyncio.run(scenario())
    assert reply.step_id == 7
    assert list(reply.next_tokens) == [(256 + 10 + 20 + 0) % 256, (99 + 5) % 256]    # one per sequence, same order
    assert (reply.compute_ms, reply.comm_ms) == (1.0, 0.5)
    seen = worker.seen[0]                                                          # what the worker actually received
    assert [s.seq_id for s in seen.seqs] == [1, 2]
    assert list(seen.seqs[1].block_table) == [4] and seen.seqs[1].start_pos == 5


def test_wait_ready_rejects_a_worker_with_the_wrong_rank():
    async def scenario():
        server, addr = await start_fake_worker(FakeWorker(rank=1))
        client = WorkerClient(addr, expected_rank=0)           # we expect rank 0 but the worker says 1
        try:
            await client.wait_ready(timeout_s=5)
        finally:
            await client.close()
            await server.stop(None)

    with pytest.raises(RuntimeError, match="rank order"):
        asyncio.run(scenario())


def test_wait_ready_times_out_when_nobody_is_listening():
    async def scenario():
        client = WorkerClient("127.0.0.1:1", expected_rank=0)  # port 1: nothing listens there
        try:
            await client.wait_ready(timeout_s=1.0)
        finally:
            await client.close()

    with pytest.raises(TimeoutError, match="not ready"):
        asyncio.run(scenario())


def test_step_fails_with_deadline_exceeded_when_the_worker_is_too_slow():
    async def scenario():
        server, addr = await start_fake_worker(FakeWorker(delay=2.0))
        client = WorkerClient(addr, expected_rank=0)
        try:
            await client.step(two_sequences(), timeout_s=0.3)
        finally:
            await client.close()
            await server.stop(None)

    with pytest.raises(grpc.aio.AioRpcError) as exc:
        asyncio.run(scenario())
    assert exc.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
