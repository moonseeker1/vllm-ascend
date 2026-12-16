import argparse, asyncio, json, pathlib, statistics, time, uuid
import aiohttp

ap=argparse.ArgumentParser()
ap.add_argument("host"); ap.add_argument("port",type=int)
ap.add_argument("cc",type=int); ap.add_argument("out")
ap.add_argument("--dataset", required=True)
args=ap.parse_args()
out=pathlib.Path(args.out); out.mkdir()
src=pathlib.Path(args.dataset)
salt=uuid.uuid4().hex
payloads=[]
take=20000
base_options={"model":"dsv4_1","max_tokens":1,"ignore_eos":True,"add_special_tokens":False,"stream":True,"stream_options":{"include_usage":True},"temperature":0.6,"cache_salt":salt}
trailer=b','+json.dumps(base_options,separators=(',',':')).encode()[1:]
selected_sha=__import__("hashlib").sha256()
with src.open("rb") as f:
    for i in range(take):
        line=f.readline()
        pre,sep,after=line.rpartition(b',"output_tokens":')
        assert sep and pre.startswith(b'{"prompt":[') and pre.endswith(b']'),i
        if i%1000==0 or i==take-1:
            assert len(json.loads(line)['prompt'])==61440,i
        selected_sha.update(line)
        payloads.append(pre+trailer)
        if (i+1)%5000==0:
            print(f"loaded {i+1}/{take}",flush=True)
assert len(payloads)==take
if selected_sha.hexdigest() != "0669022a381a3c9ffee6154c6fa74d17278c4da3babfd672e83c68315ce015a6":
    raise ValueError("Input slice differs from the 35 QPS benchmark")
out.joinpath("config.json").write_text(json.dumps({"dataset":str(src),"cc":args.cc,"rr":"inf","num_prompts":take,"cache_salt":salt,"source_slice_sha256":selected_sha.hexdigest(),"output_tokens":1,"prefix_tokens":55296}))

async def main():
    connector=aiohttp.TCPConnector(limit=args.cc,limit_per_host=args.cc)
    timeout=aiohttp.ClientTimeout(total=360,sock_connect=10,sock_read=330)
    ids=iter(range(len(payloads)))
    results=[None]*len(payloads)
    done=0
    t0=time.perf_counter()
    async with aiohttp.ClientSession(connector=connector,timeout=timeout,trust_env=False) as session:
        async def worker():
            nonlocal done
            for i in ids:
                start=time.perf_counter()
                row={"index":i,"sent_s":start-t0,"ttft_s":None,"usage":None}
                try:
                    async with session.post(f"http://{args.host}:{args.port}/v1/completions",data=payloads[i],headers={"Content-Type":"application/json"}) as response:
                        row["http_status"]=response.status
                        if response.status!=200:
                            raise RuntimeError((await response.text())[:500])
                        async for line in response.content:
                            if not line.startswith(b"data:"):
                                continue
                            payload=line[5:].strip()
                            if payload==b"[DONE]":
                                break
                            event=json.loads(payload)
                            if event.get("error"):
                                raise RuntimeError(str(event["error"])[:500])
                            for choice in event.get("choices") or []:
                                if (choice.get("text") or choice.get("token_ids")) and row["ttft_s"] is None:
                                    row["ttft_s"]=time.perf_counter()-start
                            if event.get("usage") is not None: row["usage"]=event["usage"]
                    u=row["usage"] or {}
                    if u.get("completion_tokens")!=1 or u.get("prompt_tokens")!=61440:
                        raise RuntimeError(f"unexpected token counts: {u!r}")
                except Exception as exc:
                    row["error"]=repr(exc)
                row["end_s"]=time.perf_counter()-t0
                results[i]=row
                done+=1
                if done%100==0:
                    print(f"{done}/{len(payloads)} at {row['end_s']:.1f}s",flush=True)
        await asyncio.gather(*(worker() for _ in range(args.cc)))
    duration=time.perf_counter()-t0
    valid=[r for r in results if "error" not in r]
    ttft=sorted(r["ttft_s"] for r in valid if r["ttft_s"] is not None)
    def percentile(p):
        if not ttft: return None
        i=(len(ttft)-1)*p
        a=int(i)
        return (ttft[a]+(i-a)*(ttft[min(a+1,len(ttft)-1)]-ttft[a]))*1000
    summary={"cc":args.cc,"duration":duration,"completed":len(valid),"failed":len(results)-len(valid),"request_throughput":len(valid)/duration,"total_input_tokens":61440*len(valid),"total_output_tokens":len(valid),"ttft_samples":len(ttft),"p50_ttft_ms":percentile(.5),"p90_ttft_ms":percentile(.9),"p99_ttft_ms":percentile(.99)}
    out.joinpath("details.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
    out.joinpath("result.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
    if not valid:
        print(json.dumps(results[:2],ensure_ascii=False),flush=True)
        raise SystemExit(2)

asyncio.run(main())
