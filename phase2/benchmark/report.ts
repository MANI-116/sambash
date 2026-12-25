export type TraceEvent = {
    type: string;
    configuration?: string;
    [key: string]: unknown;
};

type RunStatus = 'pending' | 'running' | 'completed' | 'cancelled' | 'failed' | 'not-run';

const settings: Record<string, object> = {
    'fixed-1': { strategy: 'fixed', windowMs: 1000 },
    'fixed-2': { strategy: 'fixed', windowMs: 2000 },
    'fixed-3': { strategy: 'fixed', windowMs: 3000 },
    vad: { strategy: 'energy-vad', frameMs: 20, silenceMs: 500, minMs: 1000, maxMs: 5000, rmsThreshold: 0.012 },
    sliding: { strategy: 'sliding', windowMs: 3000, overlapMs: 500 },
};

export class BenchmarkReport {
    readonly schemaVersion = 1;
    readonly startedAt = new Date().toISOString();
    private readonly start = performance.now();
    finishedAt: string | null = null;
    status: 'running' | 'completed' | 'cancelled' | 'failed' = 'running';
    error: string | null = null;
    model: unknown = null;
    audio: { name: string; bytes: number; durationMs?: number; sampleRate?: number; sha256?: string };
    configurations;
    readonly reference: string;
    trace: Array<TraceEvent & { elapsedMs: number; timestamp: string }> = [];

    constructor(file: { name: string; size: number }, reference: string, selected: string[]) {
        this.reference = reference;
        this.audio = { name: file.name, bytes: file.size };
        this.configurations = selected.map(id => ({
            id,
            settings: settings[id] ?? null,
            status: 'pending' as RunStatus,
            summary: null as TraceEvent | null,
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

        if (event.type === 'loading') {
            this.audio.durationMs = Number(event.audioMs);
            this.audio.sampleRate = Number(event.sampleRate);
            if (typeof event.audioSha256 === 'string') this.audio.sha256 = event.audioSha256;
            this.model = event.model ?? null;
        } else if (event.type === 'run' && run) {
            run.status = 'running';
        } else if (event.type === 'chunk' && run) {
            run.chunks.push(event);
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
