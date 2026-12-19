import { createLazPerf } from 'laz-perf';

let lazPerfPromise: Promise<any> | null = null;
function getLazPerf() {
  if (!lazPerfPromise) {
    lazPerfPromise = createLazPerf({
      locateFile: () => '/decoders/laz/laz-perf.wasm',
    });
  }
  return lazPerfPromise;
}

function rgbOffsetForFormat(pdrf: number): number {
  switch (pdrf) {
    case 2: return 20;
    case 3: return 28;
    case 5: return 28;
    case 7: return 30;
    case 8: return 30;
    case 10: return 30;
    default: return -1;
  }
}

function classOffsetForFormat(pdrf: number): number {
  return pdrf >= 6 ? 16 : 15;
}

interface CopcChunkInfo {
  byteOffset: number;
  byteSize: number;
  pointCount: number;
  pdrf: number;
  recordLen: number;
  scale: [number, number, number];
  offset: [number, number, number];
}

interface DecodeReq {
  id: number;
  url: string;
  origin: [number, number];
  stride?: number;
  copc?: CopcChunkInfo;
}

self.onmessage = async (ev: MessageEvent<DecodeReq>) => {
  const { id, url, origin, stride = 1, copc } = ev.data;
  try {
    if (copc) {
      const [lp, resp] = await Promise.all([
        getLazPerf(),
        fetch(url, {
          headers: { Range: `bytes=${copc.byteOffset}-${copc.byteOffset + copc.byteSize - 1}` },
        }),
      ]);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = new Uint8Array(await resp.arrayBuffer());
      const [sx, sy, sz] = copc.scale;
      const [ox, oy, oz] = copc.offset;
      const rgbOff = rgbOffsetForFormat(copc.pdrf);
      const clsOff = classOffsetForFormat(copc.pdrf);
      const outCount = Math.ceil(copc.pointCount / stride);
      const positions = new Float32Array(outCount * 3);
      const colors = new Uint8Array(outCount * 3);
      const classes = new Uint8Array(outCount);
      let minZ = Infinity;
      let maxZ = -Infinity;

      const dataPtr = lp._malloc(buf.byteLength);
      lp.HEAPU8.set(buf, dataPtr);
      const dec = new lp.ChunkDecoder();
      dec.open(copc.pdrf, copc.recordLen, dataPtr);
      const ptPtr = lp._malloc(copc.recordLen);
      const ptView = new DataView(lp.HEAPU8.buffer, ptPtr, copc.recordLen);

      let outIdx = 0;
      for (let i = 0; i < copc.pointCount; i++) {
        dec.getPoint(ptPtr);
        if (i % stride !== 0) continue;
        const px = ptView.getInt32(0, true) * sx + ox - origin[0];
        const py = ptView.getInt32(4, true) * sy + oy - origin[1];
        const pz = ptView.getInt32(8, true) * sz + oz;
        const o3 = outIdx * 3;
        positions[o3] = px;
        positions[o3 + 1] = py;
        positions[o3 + 2] = pz;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
        classes[outIdx] = clsOff < copc.recordLen ? ptView.getUint8(clsOff) : 0;
        if (rgbOff >= 0 && rgbOff + 6 <= copc.recordLen) {
          const r = ptView.getUint16(rgbOff, true);
          const g = ptView.getUint16(rgbOff + 2, true);
          const b = ptView.getUint16(rgbOff + 4, true);
          colors[o3] = r > 255 ? r >> 8 : r;
          colors[o3 + 1] = g > 255 ? g >> 8 : g;
          colors[o3 + 2] = b > 255 ? b >> 8 : b;
        } else {
          colors[o3] = 200;
          colors[o3 + 1] = 215;
          colors[o3 + 2] = 230;
        }
        outIdx++;
      }
      dec.delete();
      lp._free(ptPtr);
      lp._free(dataPtr);
      (self as unknown as Worker).postMessage(
        { id, count: outCount, positions, colors, classes, minZ, maxZ },
        [positions.buffer, colors.buffer, classes.buffer],
      );
      return;
    }

    const [lp, resp] = await Promise.all([getLazPerf(), fetch(url)]);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const arrayBuf = await resp.arrayBuffer();
    const bytes = new Uint8Array(arrayBuf);
    const dv = new DataView(arrayBuf);

    // Parse LAS 1.2/1.4 header
    const offsetToPoints = dv.getUint32(96, true);
    const rawFormat = dv.getUint8(104);
    const isCompressed = (rawFormat & 0x80) !== 0;
    const pdrf = rawFormat & 0x3f;
    const recordLen = dv.getUint16(105, true);
    let numPoints = dv.getUint32(107, true);
    const versionMinor = dv.getUint8(25);
    if (numPoints === 0 && versionMinor >= 4 && arrayBuf.byteLength >= 255) {
      numPoints = Number(dv.getBigUint64(247, true));
    }

    const sx = dv.getFloat64(131, true);
    const sy = dv.getFloat64(139, true);
    const sz = dv.getFloat64(147, true);
    const ox = dv.getFloat64(155, true);
    const oy = dv.getFloat64(163, true);
    const oz = dv.getFloat64(171, true);

    const rgbOff = rgbOffsetForFormat(pdrf);
    const clsOff = classOffsetForFormat(pdrf);
    const outCount = Math.ceil(numPoints / stride);
    const positions = new Float32Array(outCount * 3);
    const colors = new Uint8Array(outCount * 3);
    const classes = new Uint8Array(outCount);

    let minZ = Infinity;
    let maxZ = -Infinity;
    let maxRgb = 0;

    if (isCompressed) {
      const filePtr = lp._malloc(bytes.byteLength);
      lp.HEAPU8.set(bytes, filePtr);
      const laszip = new lp.LASZip();
      laszip.open(filePtr, bytes.byteLength);
      const ptPtr = lp._malloc(recordLen);
      const ptView = new DataView(lp.HEAPU8.buffer, ptPtr, recordLen);

      let outIdx = 0;
      for (let i = 0; i < numPoints; i++) {
        laszip.getPoint(ptPtr);
        if (i % stride !== 0) continue;
        const px = ptView.getInt32(0, true) * sx + ox - origin[0];
        const py = ptView.getInt32(4, true) * sy + oy - origin[1];
        const pz = ptView.getInt32(8, true) * sz + oz;
        const o3 = outIdx * 3;
        positions[o3] = px;
        positions[o3 + 1] = py;
        positions[o3 + 2] = pz;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
        classes[outIdx] = clsOff < recordLen ? ptView.getUint8(clsOff) : 0;
        if (rgbOff >= 0 && rgbOff + 6 <= recordLen) {
          const r = ptView.getUint16(rgbOff, true);
          const g = ptView.getUint16(rgbOff + 2, true);
          const b = ptView.getUint16(rgbOff + 4, true);
          if (r > maxRgb) maxRgb = r;
          if (g > maxRgb) maxRgb = g;
          if (b > maxRgb) maxRgb = b;
          colors[o3] = r > 255 ? r >> 8 : r;
          colors[o3 + 1] = g > 255 ? g >> 8 : g;
          colors[o3 + 2] = b > 255 ? b >> 8 : b;
        } else {
          colors[o3] = 200;
          colors[o3 + 1] = 215;
          colors[o3 + 2] = 230;
        }
        outIdx++;
      }

      laszip.delete();
      lp._free(ptPtr);
      lp._free(filePtr);
    } else {
      let outIdx = 0;
      for (let i = 0; i < numPoints; i += stride) {
        const base = offsetToPoints + i * recordLen;
        if (base + recordLen > arrayBuf.byteLength) break;
        const px = dv.getInt32(base, true) * sx + ox - origin[0];
        const py = dv.getInt32(base + 4, true) * sy + oy - origin[1];
        const pz = dv.getInt32(base + 8, true) * sz + oz;
        const o3 = outIdx * 3;
        positions[o3] = px;
        positions[o3 + 1] = py;
        positions[o3 + 2] = pz;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
        classes[outIdx] = clsOff < recordLen ? dv.getUint8(base + clsOff) : 0;
        if (rgbOff >= 0 && rgbOff + 6 <= recordLen) {
          const r = dv.getUint16(base + rgbOff, true);
          const g = dv.getUint16(base + rgbOff + 2, true);
          const b = dv.getUint16(base + rgbOff + 4, true);
          colors[o3] = r > 255 ? r >> 8 : r;
          colors[o3 + 1] = g > 255 ? g >> 8 : g;
          colors[o3 + 2] = b > 255 ? b >> 8 : b;
        } else {
          colors[o3] = 200;
          colors[o3 + 1] = 215;
          colors[o3 + 2] = 230;
        }
        outIdx++;
      }
    }

    (self as unknown as Worker).postMessage(
      { id, count: outCount, positions, colors, classes, minZ, maxZ },
      [positions.buffer, colors.buffer, classes.buffer],
    );
  } catch (err: any) {
    (self as unknown as Worker).postMessage({ id, error: err?.message || String(err) });
  }
};
