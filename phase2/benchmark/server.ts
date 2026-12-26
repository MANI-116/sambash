import express from 'express';
import { build } from 'esbuild';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';

const app = express();
let running = false;

app.get('/', (_, response) => {
    response.sendFile('index.html', { root: 'phase2/benchmark' });
});

app.get('/dashboard.js', async (_, response) => {
    const bundle = await build({
        entryPoints: ['phase2/benchmark/client.ts'],
        bundle: true,
        write: false,
    });
    response.type('js').send(bundle.outputFiles[0].text);
});

app.post('/replay', express.json({ limit: '40mb' }), (request, response) => {
    if (running) {
        response.status(409).send('A benchmark is already running.');
        return;
    }

    const { wav, reference, configurations, dataset, sampleCount } = request.body ?? {};
    const validSource = dataset === undefined
        ? typeof wav === 'string' && typeof reference === 'string' && reference.length <= 10000
        : ['svarah', 'librispeech', 'ami'].includes(dataset) && [10, 50, 100].includes(sampleCount);
    if (!validSource || !Array.isArray(configurations) ||
        !configurations.length || configurations.some(value => !['fixed-1', 'fixed-2', 'fixed-3', 'vad', 'sliding', 'full', 'silero', 'local-agreement', 'right-context', 'moonshine', 'fastconformer', 'nemotron'].includes(value))) {
        response.status(400).send('Invalid benchmark input.');
        return;
    }

    running = true;
    response.setHeader('Content-Type', 'application/x-ndjson');
    response.setHeader('Cache-Control', 'no-store');
    response.setHeader('X-Accel-Buffering', 'no');
    response.flushHeaders();

    const worker = spawn(
        process.env.STT_PYTHON ?? '.venv/bin/python',
        ['phase2/benchmark/replay.py'],
        { detached: true },
    );

    function sendError(message: string) {
        if (!response.destroyed && !response.writableEnded) {
            response.write(JSON.stringify({ type: 'error', message }) + '\n');
        }
    }

    createInterface({ input: worker.stdout }).on('line', line => {
        if (!response.destroyed && !response.writableEnded) {
            response.write(line + '\n');
        }
    });

    worker.stderr.on('data', data => console.error(data.toString()));
    worker.stdin.on('error', error => sendError(error.message));
    worker.on('error', error => sendError(error.message));
    worker.on('close', code => {
        running = false;
        if (code !== 0) sendError('Replay worker stopped. See terminal for details.');
        if (!response.destroyed) response.end();
    });

    response.on('close', () => {
        if (worker.exitCode === null && worker.pid) {
            try {
                process.kill(-worker.pid, 'SIGTERM');
            } catch {
                // The process group may already have exited.
            }
        }
    });

    worker.stdin.end(JSON.stringify(dataset === undefined
        ? { wav, reference, configurations }
        : { dataset, sampleCount, configurations }));
});

app.listen(3001, '127.0.0.1', () => {
    console.log('WAV benchmark: http://localhost:3001');
});

