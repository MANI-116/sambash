# Dataset benchmark
Use the existing speech worker, including locally configured model/beam/device.
 
From the repository root, install the benchmark dependencies in your existing Python virtual environment:
 
    .venv/bin/python -m pip install -r phase2/benchmark/requirements.txt
 
Run the dashboard:
 
    npx tsx phase2/benchmark/server.ts
 
Open http://localhost:3001 and choose an audio source and sample count.
 
- LibriSpeech test-clean: https://huggingface.co/datasets/openslr/librispeech_asr
- AMI individual headset microphone test: https://huggingface.co/datasets/edinburghcstr/ami
- Svarah test (Javed et al., Interspeech 2023): https://huggingface.co/datasets/ai4bharat/Svarah
 
The datasets are CC BY 4.0. Svarah requires accepting the access terms and authenticating with Hugging Face (e.g. `hf auth login`).
 
The loader streams a deterministic shuffled subset (seed 42, buffer 128), records the dataset revision and sample identities, and caches decoded mono PCM and a manifest under ~/.cache/sambash/datasets (override with STT_DATASET_CACHE). These are sampled tests, not official full-split leaderboard scores. Streaming may still download remote parquet shards; storage/network requirements depend on the provider. All selected strategies replay exactly the same audio samples using one model instance, with warmup excluded. The report retains the complete trace and per-recording reference/hypothesis pairs; export it before leaving the page.
 
WER is corpus-level total insertion/deletion/substitution errors divided by total reference words using JiWER with the previous benchmark's lowercase/tokenization rules. It does not normalize written numbers. P95, RTF and time metrics describe offline chunk inference, not end-to-end streaming latency.
