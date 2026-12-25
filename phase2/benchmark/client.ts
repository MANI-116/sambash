export {};

const fileInput = document.querySelector<HTMLInputElement>('#wav')!;
const preview = document.querySelector<HTMLAudioElement>('#preview')!;
const reference = document.querySelector<HTMLTextAreaElement>('#reference')!;
const runButton = document.querySelector<HTMLButtonElement>('#run')!;
const stopButton = document.querySelector<HTMLButtonElement>('#stop')!;
const status = document.querySelector<HTMLElement>('#status')!;
const progress = document.querySelector<HTMLProgressElement>('#progress')!;
const cards = document.querySelector<HTMLElement>('#cards')!;
const rows = document.querySelector<HTMLTableSectionElement>('#rows')!;
const scroll = document.querySelector<HTMLElement>('#scroll')!;
const choices = Array.from(document.querySelectorAll<HTMLInputElement>('input[type=checkbox]'));

type Card = {
    metric: HTMLElement;
    details: HTMLElement;
    transcript: HTMLElement;
    canvas: HTMLCanvasElement;
    inference: number[];
};

const runs = new Map<number, Card>();
let controller: AbortController | undefined;
let previewUrl: string | undefined;

function updateControls() {
    runButton.disabled = !!controller || !fileInput.files?.length || !choices.some(choice => choice.checked);
    stopButton.disabled = !controller;
    fileInput.disabled = !!controller;
    reference.disabled = !!controller;
    choices.forEach(choice => { choice.disabled = !!controller; });
}

fileInput.onchange = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const file = fileInput.files?.[0];
    preview.hidden = !file;
    if (file) {
        previewUrl = URL.createObjectURL(file);
        preview.src = previewUrl;
        status.textContent = 'Ready to compare.';
    }
    updateControls();
};
choices.forEach(choice => { choice.onchange = updateControls; });

function createCard(seconds: number) {
    const article = document.createElement('article');
    const title = document.createElement('h2');
    title.textContent = seconds + ' second window';
    const metric = document.createElement('div');
    metric.className = 'metric';
    metric.textContent = 'Pending';
    const details = document.createElement('p');
    details.textContent = 'Waiting for replay';
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 120;
    canvas.setAttribute('aria-label', 'Inference latency by chunk');
    const transcript = document.createElement('div');
    transcript.className = 'transcript';
    article.append(title, metric, details, canvas, transcript);
    cards.append(article);
    runs.set(seconds, { metric, details, canvas, transcript, inference: [] });
}

function drawGraphs() {
    const max = Math.max(100, ...Array.from(runs.values()).flatMap(card => card.inference));
    for (const card of runs.values()) {
        const context = card.canvas.getContext('2d')!;
        const { width, height } = card.canvas;
        context.clearRect(0, 0, width, height);
        context.strokeStyle = '#34435a';
        context.beginPath();
        context.moveTo(35, 10);
        context.lineTo(35, height - 18);
        context.lineTo(width - 10, height - 18);
        context.stroke();
        context.fillStyle = '#a5b4cb';
        context.font = '11px system-ui';
        context.fillText(Math.round(max) + ' ms', 0, 9);
        context.fillText('0', 16, height - 18);
        context.strokeStyle = '#60a5fa';
        context.lineWidth = 2;
        card.inference.forEach((value, index) => {
            const x = 35 + index * (width - 45) / Math.max(1, card.inference.length - 1);
            const y = height - 18 - value / max * (height - 30);
            if (index === 0) {
                context.beginPath();
                context.moveTo(x, y);
            } else {
                context.lineTo(x, y);
            }
            if (index === card.inference.length - 1) context.stroke();
            if (card.inference.length === 1) {
                context.fillStyle = '#60a5fa';
                context.fillRect(x - 2, y - 2, 4, 4);
            }
        });
    }
}

type Event = { type: string; seconds?: number; total?: number; index?: number;
    audioMs?: number; inferenceMs?: number; processingMs?: number; text?: string;
    wer?: number | null; errors?: number; referenceWords?: number; rtf?: number; message?: string };

function onEvent(event: Event) {
    const card = runs.get(event.seconds ?? 0);
    switch (event.type) {
        case 'loading':
            status.textContent = 'Loading Whisper — ' + (event.audioMs! / 1000).toFixed(1) + ' seconds of audio';
            break;
        case 'warming':
            status.textContent = 'Warming up GPU (excluded from results)…';
            break;
        case 'ready':
            status.textContent = 'Model ready. Starting replay.';
            break;
        case 'run':
            status.textContent = 'Running ' + event.seconds + 's windows';
            progress.max = event.total!;
            progress.value = 0;
            if (card) card.metric.textContent = 'Running';
            break;
        case 'chunk': {
            if (!card) break;
            progress.value = event.index!;
            status.textContent = event.seconds + 's windows · chunk ' + event.index + ' / ' + event.total;
            card.inference.push(event.inferenceMs!);
            if (event.text) card.transcript.textContent += event.text + ' ';
            card.details.textContent = 'Latest inference: ' + event.inferenceMs + ' ms';
            const row = rows.insertRow();
            for (const value of [event.seconds + 's', event.index + '/' + event.total,
                event.audioMs + ' ms', event.inferenceMs + ' ms', event.processingMs + ' ms', event.text || '(no speech)']) {
                row.insertCell().textContent = value;
            }
            scroll.scrollTop = scroll.scrollHeight;
            drawGraphs();
            break;
        }
        case 'summary':
            if (!card) break;
            card.metric.textContent = event.wer == null ? event.errors + ' inserted words' : event.wer + '% WER';
            card.details.textContent = 'Avg inference ' + event.inferenceMs + ' ms · Avg processing ' + event.processingMs +
                ' ms · RTF ' + event.rtf + ' · ' + event.errors + ' errors / ' + event.referenceWords + ' words';
            card.transcript.textContent = event.text || '(no speech)';
            break;
        case 'done':
            status.textContent = 'Comparison complete.';
            break;
        case 'error':
            throw new Error(event.message ?? 'Benchmark failed.');
    }
}

function encodeFile(file: File): Promise<string> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result).split(',')[1]);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(file);
    });
}

runButton.onclick = async () => {
    const file = fileInput.files?.[0];
    if (!file || controller) return;
    if (file.size > 28 * 1024 * 1024) {
        status.textContent = 'Choose a WAV smaller than 28 MiB.';
        return;
    }
    const durations = choices.filter(choice => choice.checked).map(choice => Number(choice.value));
    controller = new AbortController();
    const signal = controller.signal;
    updateControls();
    cards.replaceChildren();
    rows.replaceChildren();
    runs.clear();
    durations.forEach(createCard);
    progress.value = 0;
    status.textContent = 'Preparing WAV…';

    try {
        const wav = await encodeFile(file);
        const response = await fetch('/replay', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ wav, durations, reference: reference.value }),
            signal,
        });
        if (!response.ok || !response.body) throw new Error(await response.text());
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        let pending = '';
        let done = false;
        try {
            while (true) {
                const result = await reader.read();
                if (result.done) break;
                pending += result.value;
                const lines = pending.split('\n');
                pending = lines.pop() ?? '';
                for (const line of lines) {
                    if (!line.trim()) continue;
                    const event: Event = JSON.parse(line);
                    onEvent(event);
                    if (event.type === 'done') done = true;
                }
            }
            if (!done) throw new Error('Replay ended before completion.');
        } finally {
            await reader.cancel().catch(() => {});
        }
    } catch (error) {
        status.textContent = signal.aborted ? 'Cancelled.' : String(error);
    } finally {
        controller = undefined;
        updateControls();
    }
};
stopButton.onclick = () => controller?.abort();
drawGraphs();
updateControls();
