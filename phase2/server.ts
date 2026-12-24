import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import express from 'express';
import { createServer } from 'node:http';
import { WebSocket, WebSocketServer } from 'ws';
import { build } from 'esbuild';
import wrtc from '@roamhq/wrtc';

const { RTCPeerConnection, nonstandard } = wrtc;
const app = express();

app.get('/client.js', async (_, res) => {
    const bundle = await build({
        entryPoints: ['phase2/client.ts'],
        bundle: true,
        write: false,
    });

    res.type('js').send(bundle.outputFiles[0].text);
});

app.use(express.static('phase2/public'));

const server = createServer(app);
const signaling = new WebSocketServer({ server, maxPayload: 65536 });

signaling.on('connection', (socket) => {
    const peer = new RTCPeerConnection();
    const sinks = new Set<InstanceType<typeof nonstandard.RTCAudioSink>>();
    const pendingCandidates: RTCIceCandidateInit[] = [];
    let queue = Promise.resolve();
    let closed = false;

    function send(message: unknown) {
        if (socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify(message));
        }
    }

    const worker = spawn(process.env.STT_PYTHON ?? '.venv/bin/python', ['phase2/stt.py']);
    let ready = false;
    let busy = false;
    let submittedAt = 0;
    let bufferedAt = 0;
    let chunks: Buffer[] = [];
    let frames = 0;

    createInterface({ input: worker.stdout }).on('line', (line) => {
        try {
            const result = JSON.parse(line);
            if (result.type === 'ready') {
                ready = true;
                send(result);
                return;
            }
            busy = false;
            const report = { ...result, processingMs: Math.round(performance.now() - submittedAt) };
            console.log(report);
            send(report);
        } catch (error) {
            send({ type: 'error', message: String(error) });
        }
    });
    worker.stderr.on('data', (data) => console.error(data.toString()));
    worker.on('error', (error) => send({ type: 'error', message: error.message }));
    worker.stdin.on('error', (error) => send({ type: 'error', message: error.message }));
    worker.on('exit', (code) => {
        ready = false;
        if (!closed) send({ type: 'error', message: 'STT worker exited: ' + code });
    });

    peer.onicecandidate = ({ candidate }) => {
        if (candidate) {
            send({ type: 'ice', candidate: candidate.toJSON() });
        }
    };

    peer.ontrack = ({ track }) => {
        if (track.kind !== 'audio' || closed) return;

        // The native WebRTC stack decodes Opus into signed PCM samples.
        const sink = new nonstandard.RTCAudioSink(track);
        sinks.add(sink);
        sink.ondata = ({ samples, sampleRate, channelCount }) => {
            if (!ready || closed) return;
            if (!frames) bufferedAt = performance.now();
            const mono = Buffer.alloc(samples.length / channelCount * 2);
            for (let i = 0; i < samples.length; i += channelCount) {
                let sum = 0;
                for (let c = 0; c < channelCount; c++) sum += samples[i + c];
                mono.writeInt16LE(Math.round(sum / channelCount), i / channelCount * 2);
            }
            chunks.push(mono);
            frames += mono.length / 2;
            if (frames < sampleRate * 3) return;
            if (busy) {
                // Bound memory and explicitly report dropped audio under overload.
                chunks = [];
                frames = 0;
                send({ type: 'warning', message: 'STT overloaded; dropped audio chunk' });
                return;
            }
            busy = true;
            submittedAt = performance.now();
            worker.stdin.write(JSON.stringify({
                pcm: Buffer.concat(chunks).toString('base64'),
                sampleRate,
            }) + '\n');
            send({ type: 'buffer', bufferingMs: Math.round(submittedAt - bufferedAt) });
            chunks = [];
            frames = 0;
        };

        track.onended = () => {
            if (sinks.delete(sink)) sink.stop();
        };
    };

    socket.on('message', (raw) => {
        queue = queue.then(async () => {
            if (closed) return;
            const message = JSON.parse(raw.toString());

            if (message.type === 'offer') {
                await peer.setRemoteDescription(message.sdp);
                for (const candidate of pendingCandidates.splice(0)) {
                    await peer.addIceCandidate(candidate);
                }
                await peer.setLocalDescription(await peer.createAnswer());
                send({ type: 'answer', sdp: peer.localDescription });
            } else if (message.type === 'ice') {
                if (peer.remoteDescription) {
                    await peer.addIceCandidate(message.candidate);
                } else {
                    pendingCandidates.push(message.candidate);
                }
            }
        }).catch((error) => send({ type: 'error', message: String(error) }));
    });

    socket.on('close', () => {
        closed = true;
        for (const sink of sinks) sink.stop();
        sinks.clear();
        worker.kill();
        peer.close();
    });
});

server.listen(3000, '0.0.0.0', () => {
    console.log('Phase 2 listening on port 3000');
});
