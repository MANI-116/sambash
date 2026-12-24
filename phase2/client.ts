const button = document.querySelector<HTMLButtonElement>('#start')!;
const stopButton = document.createElement('button');
stopButton.textContent = 'Stop Microphone';
stopButton.disabled = true;
button.insertAdjacentElement('afterend', stopButton);
const output = document.querySelector<HTMLPreElement>('#log')!;
const socket = new WebSocket(location.origin.replace(/^http/, 'ws'));
const peer = new RTCPeerConnection();
const pendingCandidates: RTCIceCandidateInit[] = [];
let stream: MediaStream | undefined;
let queue = Promise.resolve();
let stopped = false;

stopButton.onclick = () => {
    stopped = true;
    stopButton.disabled = true;
    button.disabled = true;
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    peer.close();
    socket.close();
    document.getElementById('status')!.textContent = 'Stopped — refresh to restart';
};

type Metrics = { inferenceMs: number; processingMs: number; audioMs: number };
const history: Metrics[] = [];

function renderMetrics(metrics: Metrics) {
    if (![metrics.inferenceMs, metrics.processingMs, metrics.audioMs].every(Number.isFinite)) return;
    history.push(metrics);
    if (history.length > 60) history.shift();

    for (const key of ['inferenceMs', 'processingMs', 'audioMs'] as const) {
        document.getElementById(key)!.textContent = metrics[key] + ' ms';
        const svg = document.getElementById(key + '-chart')!;
        const max = Math.max(1, ...history.map(point => point[key]));
        const points = history.map((point, index) =>
            (10 + index * 280 / Math.max(1, history.length - 1)) + ',' +
            (100 - point[key] / max * 85)
        ).join(' ');
        svg.querySelector('polyline')!.setAttribute('points', points);
        svg.querySelector('circle')!.setAttribute('cx', String(10 + (history.length - 1) * 280 / Math.max(1, history.length - 1)));
        svg.querySelector('circle')!.setAttribute('cy', String(100 - metrics[key] / max * 85));
        document.getElementById(key + '-scale')!.textContent = '0–' + max + ' ms';
    }
    document.getElementById('rtf')!.textContent =
        (metrics.inferenceMs / Math.max(1, metrics.audioMs)).toFixed(2) + '×';
}

function log(message: unknown) {
    output.textContent += JSON.stringify(message) + '\n';
}

function send(message: unknown) {
    socket.send(JSON.stringify(message));
}

socket.onopen = () => { log('Loading speech model...'); };

peer.onicecandidate = ({ candidate }) => {
    if (candidate && !stopped && socket.readyState === WebSocket.OPEN) send({ type: 'ice', candidate: candidate.toJSON() });
};

peer.onconnectionstatechange = () => {
    log({ connection: peer.connectionState });
    document.getElementById('status')!.textContent = peer.connectionState;
};

socket.onmessage = ({ data }) => {
    queue = queue.then(async () => {
        const message = JSON.parse(data);

        if (stopped) return;
        if (message.type === 'ready') {
            button.disabled = false;
            log('Speech model ready');
            document.getElementById('status')!.textContent = 'Model ready';
        } else if (message.type === 'answer') {
            await peer.setRemoteDescription(message.sdp);
            for (const candidate of pendingCandidates.splice(0)) {
                await peer.addIceCandidate(candidate);
            }
        } else if (message.type === 'ice') {
            if (peer.remoteDescription) {
                await peer.addIceCandidate(message.candidate);
            } else {
                pendingCandidates.push(message.candidate);
            }
        } else if (message.type === 'transcript') {
            if (message.text) {
                document.querySelector('#transcript')!.textContent += message.text + ' ';
            }
            renderMetrics(message);
        } else {
            log(message);
        }
    }).catch((error) => log(String(error)));
};

button.onclick = async () => {
    button.disabled = true;

    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (stopped || socket.readyState !== WebSocket.OPEN) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        for (const track of stream.getAudioTracks()) {
            peer.addTrack(track, stream);
        }

        await peer.setLocalDescription(await peer.createOffer());
        send({ type: 'offer', sdp: peer.localDescription });
        stopButton.disabled = false;
    } catch (error) {
        log(String(error));
        stream?.getTracks().forEach((track) => track.stop());
        peer.close();
        socket.close();
    }
};

socket.onclose = () => {
    stopButton.disabled = true;
    button.disabled = true;
    stream?.getTracks().forEach((track) => track.stop());
    peer.close();
    document.getElementById('status')!.textContent = stopped ? 'Stopped — refresh to restart' : 'Disconnected';
    log('Signaling closed; refresh to reconnect.');
};
