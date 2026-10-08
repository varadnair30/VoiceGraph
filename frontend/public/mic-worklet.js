// AudioWorklet: microphone -> 16 kHz mono int16 PCM in 80 ms chunks (what Flux STT expects).
// Runs on the audio thread; the AudioContext's own rate (usually 48 kHz) is resampled
// by linear interpolation. Each chunk is posted to the main thread as an ArrayBuffer.

const TARGET_RATE = 16000;
const CHUNK = (TARGET_RATE * 80) / 1000; // 1280 samples

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / TARGET_RATE; // input samples per output sample
    this.position = 0; // fractional read position into the current input block
    this.previous = 0; // last sample of the previous block, for interpolation
    this.out = new Int16Array(CHUNK);
    this.filled = 0;
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    while (this.position < input.length) {
      const i = Math.floor(this.position);
      const frac = this.position - i;
      const a = i === 0 ? this.previous : input[i - 1];
      const b = input[i];
      const sample = Math.max(-1, Math.min(1, a + (b - a) * frac));
      this.out[this.filled++] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
      if (this.filled === CHUNK) {
        const chunk = this.out;
        this.port.postMessage(chunk.buffer, [chunk.buffer]);
        this.out = new Int16Array(CHUNK);
        this.filled = 0;
      }
      this.position += this.step;
    }
    this.position -= input.length;
    this.previous = input[input.length - 1];
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
