import { encodeMonoWav } from './recording.js';
import { BenchmarkReport, type TraceEvent } from './report.js';

const source = document.querySelector<HTMLSelectElement>('#source')!;
const sampleCount = document.querySelector<HTMLSelectElement>('#sample-count')!;
const datasetFields = document.querySelector<HTMLElement>('#dataset-fields')!;
const datasetNote = document.querySelector<HTMLElement>('#dataset-note')!;
const recordingFields = document.querySelector<HTMLElement>('#recording-fields')!;
const referenceFields = document.querySelector<HTMLElement>('#reference-fields')!;
const datasetReference = document.querySelector<HTMLElement>('#dataset-reference')!;
const sampleReference = document.querySelector<HTMLElement>('#sample-reference')!;
const sampleResults = document.querySelector<HTMLElement>('#sample-results')!;
const sampleRows = document.querySelector<HTMLTableSectionElement>('#sample-rows')!;
const fileInput = document.querySelector<HTMLInputElement>('#wav')!;
const recordButton = document.querySelector<HTMLButtonElement>('#record')!;
const finishButton = document.querySelector<HTMLButtonElement>('#finish-recording')!;
const download = document.querySelector<HTMLAnchorElement>('#download')!;
const recordingInfo = document.querySelector<HTMLElement>('#recording-info')!;
const preview = document.querySelector<HTMLAudioElement>('#preview')!;
const reference = document.querySelector<HTMLTextAreaElement>('#reference')!;
const runButton = document.querySelector<HTMLButtonElement>('#run')!;
const reportButton = document.querySelector<HTMLButtonElement>('#report')!;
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

const configurationLabels: Record<string, string> = {
    moonshine: 'Moonshine Medium · streaming',
    fastconformer: 'NVIDIA FastConformer · INT8 CTC',
    nemotron: 'NVIDIA Nemotron · Q8',
    'local-agreement': 'Rolling · Local Agreement',
    'right-context': 'Rolling · Right context',
    full: 'Whisper Small · full baseline',
    silero: 'Silero VAD · pause-based',
    'fixed-1': 'Fixed · 1 second',
    'fixed-2': 'Fixed · 2 seconds',
    'fixed-3': 'Fixed · 3 seconds',
    vad: 'Energy VAD · pause-based',
    sliding: 'Sliding · 3s / 0.5s overlap',
};
const native = new Set(['moonshine', 'fastconformer', 'nemotron']);
let modelFailures = 0;
const runs = new Map<string, Card>();
let controller: AbortController | undefined;
let report: BenchmarkReport | undefined;
let previewUrl: string | undefined;
let selectedFile: File | undefined;
let recordingState: 'idle' | 'requesting' | 'recording' | 'encoding' = 'idle';
let recorder: MediaRecorder | undefined;
let captureTimer: number | undefined;
let captureLimit: number | undefined;

function updateControls() {
    const capturing = recordingState !== 'idle';
    const isDataset = source.value !== 'recording';
    runButton.disabled = !!controller || capturing || (!isDataset && !selectedFile) || !choices.some(choice => choice.checked);
    source.disabled = !!controller || capturing;
    sampleCount.disabled = !!controller || capturing;
    datasetFields.hidden = !isDataset;
    recordingFields.hidden = isDataset;
    referenceFields.hidden = isDataset;
    datasetReference.hidden = !isDataset;
    datasetNote.textContent = source.value === 'svarah'
        ? 'Requires Svarah access approval and Hugging Face login. Cached after first download.'
        : 'Fixed-seed test subset. First run downloads and caches audio.';
    stopButton.disabled = !controller;
    reportButton.disabled = !report;
    recordButton.disabled = !!controller || capturing;
    finishButton.disabled = recordingState !== 'recording';
    fileInput.disabled = !!controller || capturing;
    reference.disabled = !!controller || capturing;
    choices.forEach(choice => { choice.disabled = !!controller || capturing; });
}

source.onchange = () => {
    status.textContent = source.value === 'recording' ? 'Record speech or select a WAV.' : 'Select strategies and run the dataset benchmark.';
    updateControls();
};
sampleCount.onchange = updateControls;

function selectRecording(file: File) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    download.href = previewUrl;
    download.download = file.name;
    download.hidden = false;
    recordingInfo.textContent = file.name;
    status.textContent = 'Recording ready. Listen, then run the comparison.';
    updateControls();
}

fileInput.onchange = () => {
    const file = fileInput.files?.[0];
    if (file) selectRecording(file);
};

function clearCaptureTimers() {
    window.clearInterval(captureTimer);
    window.clearTimeout(captureLimit);
}

function stopRecording() {
    if (recorder?.state === 'recording') {
        recordingState = 'encoding';
        clearCaptureTimers();
        updateControls();
        status.textContent = 'Preparing WAV…';
        recorder.stop();
        recorder.stream.getTracks().forEach(track => track.stop());
    }
}

recordButton.onclick = async () => {
    recordingState = 'requesting';
    preview.pause();
    updateControls();
    status.textContent = 'Waiting for microphone permission…';
    let stream: MediaStream | undefined;

    try {
        stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                noiseSuppression: true,
                echoCancellation: true,
                autoGainControl: true,
            },
        });

        const capture = new MediaRecorder(stream);
        recorder = capture;
        const chunks: Blob[] = [];
        let recordingFailed = false;
        const startedAt = performance.now();

        capture.ondataavailable = event => {
            if (event.data.size) chunks.push(event.data);
        };

        capture.onerror = () => {
            recordingFailed = true;
            clearCaptureTimers();
            stream?.getTracks().forEach(track => track.stop());
            recorder = undefined;
            recordingState = 'idle';
            status.textContent = 'Microphone recording failed. Try again.';
            updateControls();
        };

        capture.onstop = async () => {
            clearCaptureTimers();
            stream?.getTracks().forEach(track => track.stop());
            if (recordingFailed) return;
            recordingState = 'encoding';
            updateControls();
            let audioContext: AudioContext | undefined;

            try {
                const blob = new Blob(chunks, { type: capture.mimeType });
                audioContext = new AudioContext();
                const audio = await audioContext.decodeAudioData(await blob.arrayBuffer());
                const wav = encodeMonoWav(audio);
                const file = new File([wav], 'sambash-recording.wav', { type: 'audio/wav' });
                fileInput.value = '';
                selectRecording(file);
                recordingInfo.textContent = audio.duration.toFixed(1) + ' seconds · ' +
                    audio.sampleRate + ' Hz · mono WAV';
            } catch (error) {
                status.textContent = 'Could not decode the recording: ' + String(error);
            } finally {
                if (audioContext) await audioContext.close().catch(() => {});
                recorder = undefined;
                recordingState = 'idle';
                updateControls();
            }
        };

        capture.start();
        recordingState = 'recording';
        updateControls();
        status.textContent = 'Recording… 0:00';
        captureTimer = window.setInterval(() => {
            const seconds = Math.floor((performance.now() - startedAt) / 1000);
            status.textContent = 'Recording… ' + Math.floor(seconds / 60) + ':' +
                String(seconds % 60).padStart(2, '0');
        }, 250);
        captureLimit = window.setTimeout(stopRecording, 179000);
    } catch (error) {
        clearCaptureTimers();
        stream?.getTracks().forEach(track => track.stop());
        recorder = undefined;
        recordingState = 'idle';
        status.textContent = 'Microphone unavailable: ' + String(error);
        updateControls();
    }
};

finishButton.onclick = stopRecording;
choices.forEach(choice => { choice.onchange = updateControls; });

function createCard(configuration: string) {
    const article = document.createElement('article');
    const title = document.createElement('h2');
    title.textContent = configurationLabels[configuration];
    const metric = document.createElement('div');
    metric.className = 'metric';
    metric.textContent = 'Pending';
    const details = document.createElement('div');
    details.className = 'details';
    details.textContent = 'Waiting for replay';
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 120;
    canvas.setAttribute('aria-label', native.has(configuration) ? 'Processing latency by recording' : 'Inference latency by chunk');
    const transcript = document.createElement('div');
    transcript.className = 'transcript';
    const chartLabel = document.createElement('div');
    chartLabel.className = 'chart-label';
    chartLabel.textContent = native.has(configuration) ? 'Processing per recording' : 'Inference per chunk';
    const transcriptLabel = document.createElement('div');
    transcriptLabel.className = 'transcript-label';
    transcriptLabel.textContent = 'Transcript';
    article.append(title, metric, details, chartLabel, canvas, transcriptLabel, transcript);
    cards.append(article);
    runs.set(configuration, { metric, details, canvas, transcript, inference: [] });
}

function drawGraphs() {
    const max = Array.from(runs.values()).reduce((maximum, card) => card.inference.reduce((m, v) => Math.max(m, v), maximum), 100);
    for (const card of runs.values()) {
        const context = card.canvas.getContext('2d')!;
        const { width, height } = card.canvas;
        context.clearRect(0, 0, width, height);
        context.strokeStyle = '#dcded7';
        context.beginPath();
        context.moveTo(35, 10);
        context.lineTo(35, height - 18);
        context.lineTo(width - 10, height - 18);
        context.stroke();
        context.fillStyle = '#666a62';
        context.font = '11px system-ui';
        context.fillText(Math.round(max) + ' ms', 0, 9);
        context.fillText('0', 16, height - 18);
        context.strokeStyle = '#365c46';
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
                context.fillStyle = '#365c46';
                context.fillRect(x - 2, y - 2, 4, 4);
            }
        });
    }
}

type Event = TraceEvent & { type: string; configuration?: string; startMs?: number; endMs?: number; mergedText?: string; totalInferenceMs?: number; submittedAudioMs?: number; total?: number; index?: number;
    audioMs?: number; inferenceMs?: number; processingMs?: number; text?: string;
    sampleId?: string; sampleIndex?: number; sampleCount?: number; reference?: string; aggregate?: Event;
    wer?: number | null; errors?: number; referenceWords?: number; rtf?: number; message?: string; chunks?: number };

function onEvent(event: Event) {
    const card = runs.get(event.configuration ?? '');
    switch (event.type) {
        case 'dataset-loading':
            status.textContent = 'Downloading dataset metadata and samples…';
            break;
        case 'dataset-progress':
            status.textContent = 'Preparing dataset: ' + event.loaded + ' / ' + event.requested;
            progress.max = Number(event.requested);
            progress.value = Number(event.loaded);
            break;
        case 'dataset-ready':
            status.textContent = event.cached ? 'Using cached dataset.' : 'Dataset cached.';
            break;
        case 'sample':
            sampleReference.textContent = 'Sample ' + event.sampleIndex + ' / ' + event.sampleCount + '\n' + event.reference;
            break;
        case 'loading':
            status.textContent = 'Loading ' + String(event.engine ?? 'Whisper') + ' — ' + (event.audioMs! / 1000).toFixed(1) + ' seconds of audio';
            break;
        case 'model-ready':
            status.textContent = 'Loaded ' + String(event.engine);
            break;
        case 'model-error':
            modelFailures++;
            if (card) { card.metric.textContent = 'Failed'; card.transcript.textContent = event.message ?? 'Model failed'; }
            break;
        case 'partial':
            if (card) card.transcript.textContent = event.text ?? '';
            break;
        case 'warming':
            status.textContent = 'Warming up model (excluded from results)…';
            break;
        case 'ready':
            status.textContent = 'Model ready. Starting replay.';
            break;
        case 'run':
            status.textContent = (event.sampleId ? 'Sample ' + event.sampleIndex + '/' + event.sampleCount + ' · ' : '') + 'Running ' + configurationLabels[event.configuration!];
            progress.max = event.total!;
            progress.value = 0;
            if (card) card.metric.textContent = 'Running';
            break;
        case 'chunk': {
            if (!card) break;
            progress.value = event.index!;
            status.textContent = (event.sampleId ? 'Sample ' + event.sampleIndex + '/' + event.sampleCount + ' · ' : '') + configurationLabels[event.configuration!] + ' · chunk ' + event.index + ' / ' + event.total;
            card.inference.push(event.inferenceMs ?? event.processingMs!);
            card.transcript.textContent = event.committedText !== undefined
                ? 'Confirmed: ' + event.committedText + '\n\nProvisional: ' + event.partialText
                : event.mergedText ?? '';
            card.details.textContent = 'Latest processing: ' + event.processingMs + ' ms';
            const row = rows.insertRow();
            for (const value of [configurationLabels[event.configuration!], (event.sampleId ? event.sampleId + ' · ' : '') + event.index + '/' + event.total,
                event.startMs + '–' + event.endMs + ' ms',
                event.audioMs + ' ms', event.inferenceMs == null ? 'N/A' : event.inferenceMs + ' ms', event.processingMs + ' ms', event.text || '(no speech)']) {
                row.insertCell().textContent = value;
            }
            if (rows.rows.length > 500) rows.deleteRow(0);
            scroll.scrollTop = scroll.scrollHeight;
            if (card.inference.length > 500) card.inference.shift();
            drawGraphs();
            break;
        }
        case 'sample-summary': {
            if (!card) break;
            const row = sampleRows.insertRow();
            for (const value of [event.sampleId!, configurationLabels[event.configuration!],
                event.wer == null ? 'N/A' : event.wer + '%', event.totalInferenceMs == null ? 'N/A' : event.totalInferenceMs + ' ms',
                event.reference ?? '', event.text || '(no speech)']) {
                row.insertCell().textContent = value;
            }
            card.metric.textContent = event.aggregate?.wer == null ? 'N/A' : event.aggregate.wer + '% WER';
            card.details.textContent = 'Completed ' + event.sampleIndex + ' / ' + event.sampleCount + ' recordings';
            break;
        }
        case 'summary':
            if (!card) break;
            card.metric.textContent = event.wer == null ? event.errors + ' inserted words' : event.wer + '% WER';
            const grid = document.createElement('dl');
            grid.className = 'metric-grid';
            const values = [
                ['Avg inference', event.inferenceMs == null ? 'N/A' : event.inferenceMs + ' ms'],
                ['Avg processing', event.processingMs + ' ms'],
                ['P95 inference', event.p95InferenceMs == null ? 'N/A' : event.p95InferenceMs + ' ms'],
                ...(native.has(event.configuration!) ? [['P95 processing', event.p95ProcessingMs + ' ms'], ['First partial (unpaced)', event.avgFirstPartialMs == null ? 'N/A' : event.avgFirstPartialMs + ' ms']] : []),
                ['Insertions / deletions / substitutions', String(event.insertions) + ' / ' + String(event.deletions) + ' / ' + String(event.substitutions)],
                ...(event.sampleCount ? [['Recordings', String(event.sampleCount)]] : []),
                ['Total inference', event.totalInferenceMs == null ? 'N/A' : event.totalInferenceMs + ' ms'],
                ['Segmentation', String(event.segmentationMs ?? 0) + ' ms'],
                ['Processing RTF (all models)', String(event.processingRtf)],
                ...(!native.has(event.configuration!) ? [['Inference RTF', String(event.rtf)]] : []),
                ['Word errors', event.errors + ' / ' + event.referenceWords],
                ['Chunks', String(event.chunks)],
                ['Audio submitted', event.submittedAudioMs + ' ms'],
                ['Audio workload', String(event.audioWorkloadRatio ?? 'N/A') + '×'],
                ...(event.avgConfirmationMs != null ? [
                    ['Avg simulated confirmation', event.avgConfirmationMs + ' ms'],
                    ['Revision updates', event.revisionRate == null ? 'N/A' : event.revisionRate + '%'],
                    ['Forced words', String(event.forcedWords)],
                    ['Unconfirmed audio trimmed', event.droppedUnconfirmedMs + ' ms'],
                ] : []),
            ];
            for (const [label, value] of values) {
                const item = document.createElement('div');
                const term = document.createElement('dt');
                const definition = document.createElement('dd');
                term.textContent = label;
                definition.textContent = value;
                item.append(term, definition);
                grid.append(item);
            }
            card.details.replaceChildren(grid);
            card.transcript.textContent = event.sampleCount ? 'See per-recording results below.' : event.text || '(no speech)';
            break;
        case 'done':
            status.textContent = modelFailures ? 'Comparison finished with ' + modelFailures + ' failed configurations.' : 'Comparison complete.';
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
    const file = selectedFile;
    const dataset = source.value !== 'recording' ? source.value : undefined;
    if ((!dataset && !file) || controller || recordingState !== 'idle') return;
    if (!dataset && file!.size > 28 * 1024 * 1024) {
        status.textContent = 'Choose a WAV smaller than 28 MiB.';
        return;
    }
    const configurations = choices.filter(choice => choice.checked).map(choice => choice.value);
    const count = Number(sampleCount.value);
    report = new BenchmarkReport(dataset ? { name: dataset, size: 0 } : file!,
        dataset ? '' : reference.value, configurations, dataset ? { id: dataset, sampleCount: count } : undefined);
    sampleResults.hidden = !dataset;
    sampleRows.replaceChildren();
    sampleReference.textContent = '';
    controller = new AbortController();
    const signal = controller.signal;
    updateControls();
    cards.replaceChildren();
    rows.replaceChildren();
    runs.clear();
    modelFailures = 0;
    configurations.forEach(createCard);
    progress.value = 0;
    status.textContent = dataset ? 'Preparing dataset…' : 'Preparing WAV…';

    try {
        const body = dataset ? { dataset, sampleCount: count, configurations }
            : { wav: await encodeFile(file!), configurations, reference: reference.value };
        const response = await fetch('/replay', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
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
                    report.record(event);
                    onEvent(event);
                    if (event.type === 'done') done = true;
                }
            }
            if (!done) throw new Error('Replay ended before completion.');
            report.finish(modelFailures ? 'failed' : 'completed', modelFailures ? 'One or more configurations failed.' : null);
        } finally {
            await reader.cancel().catch(() => {});
        }
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        report.finish(signal.aborted ? 'cancelled' : 'failed', signal.aborted ? null : message);
        status.textContent = signal.aborted ? 'Cancelled.' : String(error);
    } finally {
        controller = undefined;
        updateControls();
    }
};
reportButton.onclick = () => {
    if (!report) return;
    const url = URL.createObjectURL(new Blob([report.serialize()], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'sambash-benchmark-' + report.startedAt.replace(/[:.]/g, '-') + '.json';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
};

stopButton.onclick = () => controller?.abort();
drawGraphs();
updateControls();

