/** Convert decoded browser audio to signed 16-bit mono PCM WAV. */
export function encodeMonoWav(audio: Pick<AudioBuffer, 'sampleRate' | 'length' | 'numberOfChannels' | 'getChannelData'>): ArrayBuffer {
    const frameCount = audio.length;
    const dataSize = frameCount * 2;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);

    function writeText(offset: number, value: string) {
        for (let i = 0; i < value.length; i++) {
            view.setUint8(offset + i, value.charCodeAt(i));
        }
    }

    writeText(0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeText(8, 'WAVE');
    writeText(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, audio.sampleRate, true);
    view.setUint32(28, audio.sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeText(36, 'data');
    view.setUint32(40, dataSize, true);

    const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
    for (let frame = 0; frame < frameCount; frame++) {
        let sum = 0;
        for (const channel of channels) sum += channel[frame];
        const sample = Math.max(-1, Math.min(1, sum / channels.length));
        view.setInt16(44 + frame * 2, Math.max(-32768, Math.min(32767, Math.round(sample * 32768))), true);
    }

    return buffer;
}
