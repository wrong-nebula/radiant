/**
 * GPU-side timing for RADIANT compute passes using WebGPU `timestamp-query`.
 *
 * `performance.now()` around `queue.submit()` + `onSubmittedWorkDone()` measures browser IPC and
 * scheduling latency on top of the actual GPU work. This helper records begin/end-of-pass GPU
 * timestamps instead, so reported numbers are the time the GPU itself spent executing the pass.
 */

export interface GpuStageTiming {
  label: string;
  ms: number;
}

export class GpuTimer {
  public readonly capacity: number;
  private readonly device: GPUDevice;
  private readonly querySet: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  private labels: string[] = [];
  private pending = false;

  constructor(device: GPUDevice, capacity = 256) {
    this.device = device;
    this.capacity = capacity;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: capacity * 2 });
    this.resolveBuf = device.createBuffer({
      size: capacity * 2 * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.readBuf = device.createBuffer({
      size: capacity * 2 * 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  public static isSupported(device: GPUDevice | null | undefined): boolean {
    return Boolean(device && device.features && device.features.has('timestamp-query'));
  }

  /** True while a previous frame's timestamps are still being read back (skip timing this frame). */
  public get busy(): boolean {
    return this.pending;
  }

  public reset(): void {
    this.labels = [];
  }

  /** Begin a compute pass whose GPU begin/end timestamps are recorded under `label`. */
  public beginPass(enc: GPUCommandEncoder, label: string): GPUComputePassEncoder {
    const idx = this.labels.length;
    if (idx >= this.capacity) {
      return enc.beginComputePass({ label });
    }
    this.labels.push(label);
    return enc.beginComputePass({
      label,
      timestampWrites: {
        querySet: this.querySet,
        beginningOfPassWriteIndex: idx * 2,
        endOfPassWriteIndex: idx * 2 + 1,
      },
    });
  }

  /** Append the query resolve + copy to `enc` (call after the last timed pass has ended). */
  public resolve(enc: GPUCommandEncoder): void {
    const n = this.labels.length;
    if (n === 0) return;
    enc.resolveQuerySet(this.querySet, 0, n * 2, this.resolveBuf, 0);
    enc.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, n * 2 * 8);
  }

  /** Read back the timestamps of the passes recorded since the last `reset()`. */
  public async read(): Promise<{ totalMs: number; spanMs: number; stages: GpuStageTiming[] }> {
    const n = this.labels.length;
    if (n === 0) return { totalMs: 0, spanMs: 0, stages: [] };
    const labels = this.labels.slice();
    this.pending = true;
    try {
      await this.readBuf.mapAsync(GPUMapMode.READ, 0, n * 2 * 8);
      const ts = new BigUint64Array(this.readBuf.getMappedRange(0, n * 2 * 8).slice(0));
      this.readBuf.unmap();
      const stages: GpuStageTiming[] = [];
      let totalNs = 0n;
      for (let i = 0; i < n; i++) {
        const b = ts[i * 2];
        const e = ts[i * 2 + 1];
        const d = e > b ? e - b : 0n;
        totalNs += d;
        stages.push({ label: labels[i], ms: Number(d) / 1e6 });
      }
      const first = ts[0];
      const last = ts[n * 2 - 1];
      const spanNs = last > first ? last - first : 0n;
      return { totalMs: Number(totalNs) / 1e6, spanMs: Number(spanNs) / 1e6, stages };
    } finally {
      this.pending = false;
    }
  }

  public destroy(): void {
    this.querySet.destroy();
    this.resolveBuf.destroy();
    this.readBuf.destroy();
  }
}
