const button = document.querySelector<HTMLButtonElement>('#start')!;
const output = document.querySelector<HTMLPreElement>('#log')!;
const socket = new WebSocket(location.origin.replace(/^http/, 'ws'));
const peer = new RTCPeerConnection();
const pendingCandidates: RTCIceCandidateInit[] = [];
let stream: MediaStream | undefined;
let queue = Promise.resolve();

function log(message: unknown) {
    output.textContent += JSON.stringify(message) + '\n';
}

function send(message: unknown) {
    socket.send(JSON.stringify(message));
}

socket.onopen = () => { log('Loading speech model...'); };

peer.onicecandidate = ({ candidate }) => {
    if (candidate) send({ type: 'ice', candidate: candidate.toJSON() });
};

peer.onconnectionstatechange = () => {
    log({ connection: peer.connectionState });
};

socket.onmessage = ({ data }) => {
    queue = queue.then(async () => {
        const message = JSON.parse(data);

        if (message.type === 'ready') {
            button.disabled = false;
            log('Speech model ready');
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
            document.querySelector('#metrics')!.textContent =
                'Inference: ' + message.inferenceMs + ' ms | Worker round trip: ' +
                message.processingMs + ' ms | Audio: ' + message.audioMs + ' ms';
        } else {
            log(message);
        }
    }).catch((error) => log(String(error)));
};

button.onclick = async () => {
    button.disabled = true;

    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        for (const track of stream.getAudioTracks()) {
            peer.addTrack(track, stream);
        }

        await peer.setLocalDescription(await peer.createOffer());
        send({ type: 'offer', sdp: peer.localDescription });
    } catch (error) {
        log(String(error));
        stream?.getTracks().forEach((track) => track.stop());
        peer.close();
        socket.close();
    }
};

socket.onclose = () => {
    button.disabled = true;
    stream?.getTracks().forEach((track) => track.stop());
    peer.close();
    log('Signaling closed; refresh to reconnect.');
};
