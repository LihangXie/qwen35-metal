"""Opt-in Metal integration checks. Run QWEN_TEST_METAL=1 python -m unittest tests.test_worker."""
import asyncio
import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.environ.get("QWEN_TEST_METAL") == "1", "requires Apple GPU and packed weights")
class WorkerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from tools.models import DEFAULT_MODEL, PRESETS, ROOT
        from tools.serve import Pool
        preset = PRESETS[os.environ.get("QWEN_TEST_MODEL") or DEFAULT_MODEL]
        self.args = SimpleNamespace(binary=ROOT / "build/qwen-metal", weights=preset.weights,
                                    context=4096, prefix_cache_slots=4, workers=1,
                                    queue_timeout=0.03, worker_timeout=30)
        self.pool = Pool(self.args)
        self.worker = self.pool.workers[0]
        self.addAsyncCleanup(self.worker.close)
        await self.worker.start()

    async def complete(self, prompt, limit=8):
        from tools.serve import TERMINAL
        async with self.pool.lease() as worker:
            await worker.command((" ".join(map(str, [limit, 248046, *prompt])) + "\n").encode())
            label, cached, ms = (await worker.read()).split()
            self.assertEqual(label, b"prefill")
            self.assertGreater(float(ms), 0)
            output = []
            while (line := await worker.read()) not in TERMINAL:
                output.append(int(line))
            self.assertTrue(output)
            return int(cached), output

    async def test_prefix_branch_and_cancel(self):
        # First EOS marks the shared system/tool prefix. The changed branch
        # must also agree with a fresh run after invalidating the entire cache.
        prefix = [17, 25, 31, 43] * 146 + [248046]
        a = prefix + [42] * 183
        b = prefix + [55] * 119
        hits, cold = await self.complete(a)
        self.assertEqual(hits, 0)
        hits, warm = await self.complete(a, 5)
        self.assertEqual(hits, 736)
        self.assertEqual(warm, cold[:5])
        hits, branch = await self.complete(b)
        self.assertEqual(hits, 576)
        self.assertEqual((await self.complete([123]))[0], 0)
        self.assertEqual(await self.complete(b), (0, branch))
        async with self.pool.lease() as worker:
            await worker.command(b"32 248046 " + b"72 " * 3000 + b"\n")
            await asyncio.sleep(0.1)
            await worker.cancel()
        self.assertEqual(await self.complete(a), (0, cold))

    async def test_queue_and_crash_recovery(self):
        from tools.serve import APIError
        task = asyncio.create_task(self.pool.supervise(self.worker))
        try:
            async with self.pool.lease() as worker:
                with self.assertRaises(APIError) as err:
                    await self.complete([23])
                self.assertEqual(err.exception.code, "queue_timeout")
                old = worker.process
                await worker.command(b"8 248046 " + b"72 " * 3000 + b"\n")
                old.kill()
                with self.assertRaises(APIError):
                    await worker.read()
                await old.wait()
            async with asyncio.timeout(30):
                while not self.pool.ready:
                    await asyncio.sleep(0.05)
            self.assertIsNot(old, self.worker.process)
            self.assertEqual((await self.complete([23]))[0], 0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
