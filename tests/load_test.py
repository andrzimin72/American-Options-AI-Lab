"""
Load test script for American Options AI Lab
"""
import asyncio
import aiohttp
import time
import statistics
from typing import List

async def make_request(session: aiohttp.ClientSession, request_id: int) -> dict:
    """Make a single pricing request."""
    url = "http://localhost/price"
    payload = {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "N_steps": 50,
        "option_type": "put",
        "model_type": "mdp"
    }
    
    start = time.perf_counter()
    async with session.post(url, json=payload) as response:
        elapsed = (time.perf_counter() - start) * 1000
        data = await response.json()
        return {
            "request_id": request_id,
            "status": response.status,
            "response_time_ms": elapsed,
            "cached": data.get("cached", False),
            "price": data.get("price")
        }

async def load_test(num_requests: int = 100, concurrency: int = 10):
    """Run load test with specified concurrency."""
    print(f"🚀 Starting load test: {num_requests} requests, {concurrency} concurrent")
    
    semaphore = asyncio.Semaphore(concurrency)
    
    async def limited_request(session, request_id):
        async with semaphore:
            return await make_request(session, request_id)
    
    async with aiohttp.ClientSession() as session:
        start_time = time.perf_counter()
        
        tasks = [limited_request(session, i) for i in range(num_requests)]
        results = await asyncio.gather(*tasks)
        
        total_time = time.perf_counter() - start_time
    
    # Analyze results
    response_times = [r["response_time_ms"] for r in results]
    cached_count = sum(1 for r in results if r["cached"])
    
    print("\n" + "="*60)
    print("📊 LOAD TEST RESULTS")
    print("="*60)
    print(f"Total Requests: {num_requests}")
    print(f"Concurrency: {concurrency}")
    print(f"Total Time: {total_time:.2f}s")
    print(f"Requests/Second: {num_requests / total_time:.2f}")
    print(f"\nResponse Time Statistics:")
    print(f"  Mean: {statistics.mean(response_times):.2f} ms")
    print(f"  Median: {statistics.median(response_times):.2f} ms")
    print(f"  Min: {min(response_times):.2f} ms")
    print(f"  Max: {max(response_times):.2f} ms")
    print(f"  Std Dev: {statistics.stdev(response_times):.2f} ms")
    print(f"\nCache Statistics:")
    print(f"  Cache Hits: {cached_count} ({cached_count/num_requests*100:.1f}%)")
    print(f"  Cache Misses: {num_requests - cached_count} ({(num_requests-cached_count)/num_requests*100:.1f}%)")
    print("="*60)

if __name__ == "__main__":
    asyncio.run(load_test(num_requests=500, concurrency=50))