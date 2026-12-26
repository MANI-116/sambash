export type TraceEvent = {
    type: string;
    configuration?: string;
    [key: string]: unknown;
};

type RunStatus = 'pending' | 'running' | 'completed' | 'cancelled' | 'failed' | 'not-run';

const settings: Record<string, object> = {
    moonshine: { strategy: 'native-streaming', frameMs: 200 },
    fastconformer: { strategy: 'native-streaming', frameMs: 200 },
    nemotron: { strategy: 'native-streaming', frameMs: 200 },
    'local-agreement': { strategy: 'rolling', commit: 'two consecutive matching word prefixes', stepMs: 2000, softLimitMs: 15000, externalVad: false },
    'right-context': { strategy: 'rolling', commit: 'word timestamp at least 1s behind audio end', stepMs: 2000, rightContextMs: 1000, softLimitMs: 15000, externalVad: false },
    full: { strategy: 'full-recording', externalChunking: false },
    silero: { strategy: 'silero-vad', threshold: 0.5, silenceMs: 500, minMs: 1000, maxMs: 5000, speechPadMs: 0, detectorSampleRate: 16000, preservesSilence: true, backend: 'faster-whisper bundled Silero CPU ONNX' },
    'fixed-1': { strategy: 'fixed', windowMs: 1000 },
    'fixed-2': { strategy: 'fixed', windowMs: 2000 },
    'fixed-3': { strategy: 'fixed', windowMs: 3000 },
    vad: { strategy: 'energy-vad', frameMs: 20, silenceMs: 500, minMs: 1000, maxMs: 5000, rmsThreshold: 0.012 },
    sliding: { strategy: 'sliding', windowMs: 3000, overlapMs: 500 },
};

export class BenchmarkReport {
    readonly schemaVersion = 3;
    dataset: unknown = null;
    evaluator: unknown = null;
    samples: TraceEvent[] = [];
    readonly startedAt = new Date().toISOString();
    private readonly start = performance.now();
    finishedAt: string | null = null;
    status: 'running' | 'completed' | 'cancelled' | 'failed' = 'running';
    error: string | null = null;
    model: unknown = null;
    models: Record<string, unknown> = {};
    audio: { name: string; bytes: number | null; durationMs?: number; sampleRate?: number; sha256?: string };
    configurations;
    readonly reference: string;
    trace: Array<TraceEvent & { elapsedMs: number; timestamp: string }> = [];

    constructor(file: { name: string; size: number }, reference: string, selected: string[], dataset?: { id: string; sampleCount: number }) {
        this.dataset = dataset ?? null;
        this.reference = reference;
        this.audio = { name: file.name, bytes: dataset ? null : file.size };
        this.configurations = selected.map(id => ({
            id,
            settings: settings[id] ?? null,
            status: 'pending' as RunStatus,
            summary: null as TraceEvent | null,
            partialSummary: null as unknown,
            samples: [] as TraceEvent[],
            chunks: [] as TraceEvent[],
        }));
    }

    record(event: TraceEvent) {
        this.trace.push({
            ...event,
            elapsedMs: Math.round(performance.now() - this.start),
            timestamp: new Date().toISOString(),
        });
        const run = this.configurations.find(item => item.id === event.configuration);

        if (event.type === 'dataset-ready') {
            this.dataset = event.dataset;
        } else if (event.type === 'sample') {
            this.samples.push(event);
        } else if (event.type === 'loading') {
            this.evaluator = event.evaluator ?? null;
            if (event.dataset) this.dataset = event.dataset;
            this.audio.durationMs = Number(event.audioMs);
            if (typeof event.sampleRate === 'number') this.audio.sampleRate = event.sampleRate;
            if (typeof event.audioSha256 === 'string') this.audio.sha256 = event.audioSha256;
            if (event.model) this.model = event.model;
        } else if (event.type === 'model-ready') {
            this.models[String(event.engine)] = event.model;
            if (event.engine === 'whisper') this.model = event.model;
        } else if (event.type === 'model-error' && run) {
            run.status = 'failed';
        } else if (event.type === 'run' && run) {
            run.status = 'running';
        } else if (event.type === 'chunk' && run) {
            run.chunks.push(event);
        } else if (event.type === 'sample-summary' && run) {
            run.samples.push(event);
            run.partialSummary = event.aggregate;
        } else if (event.type === 'summary' && run) {
            run.summary = event;
            run.status = 'completed';
        }
    }

    finish(status: 'completed' | 'cancelled' | 'failed', error: string | null = null) {
        if (this.status !== 'running') return;
        this.status = status;
        this.error = error;
        this.finishedAt = new Date().toISOString();
        for (const run of this.configurations) {
            if (run.status === 'running') run.status = status === 'cancelled' ? 'cancelled' : 'failed';
            if (run.status === 'pending') run.status = 'not-run';
        }
        this.record({ type: 'report-finished', status, error });
    }

    serialize() {
        const { start, ...report } = this;
        return JSON.stringify(report, null, 2);
    }
}

