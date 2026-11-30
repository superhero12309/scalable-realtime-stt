/* Capture mono float32 at the AudioContext's actual sample rate. */
class PCMRecorder extends AudioWorkletProcessor {
  constructor({processorOptions = {}}) {
    super();
    this.frameSamples = Math.round(sampleRate * (processorOptions.frameMs || 80) / 1000);
    this.frame = new Float32Array(this.frameSamples);
    this.used = 0;
    this.running = true;
    this.port.onmessage = ({data}) => {
      if (data === 'stop') {
        this.running = false;
        if (this.used) this.port.postMessage(this.frame.slice(0, this.used).buffer);
        this.port.postMessage('stopped');
      }
    };
  }
  process(inputs) {
    if (!this.running) return false;
    const channels = inputs[0];
    if (!channels || !channels.length) return true;
    for (let sample = 0; sample < channels[0].length; sample++) {
      let mono = 0;
      for (const channel of channels) mono += channel[sample] / channels.length;
      this.frame[this.used++] = mono;
      if (this.used === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Float32Array(this.frameSamples);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm-recorder', PCMRecorder);
