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
        let lastReport = 0;

        sink.ondata = ({ samples, sampleRate, channelCount }) => {
            let sumSquares = 0;
            for (const sample of samples) {
                sumSquares += (sample / 32768) ** 2;
            }

            const rms = Math.sqrt(sumSquares / Math.max(samples.length, 1));
            if (Date.now() - lastReport >= 1000) {
                lastReport = Date.now();
                const stats = { type: 'pcm', sampleRate, channelCount, samples: samples.length, rms };
                console.log(stats);
                send(stats);
            }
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
        peer.close();
    });
});

server.listen(3000, '0.0.0.0', () => {
    console.log('Phase 2 listening on port 3000');
});
