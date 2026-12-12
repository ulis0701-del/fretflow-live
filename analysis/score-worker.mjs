// Static counterpart to tools/analyze.py. One worker per take, terminated on cancel.
import { env, InferenceSession, Tensor } from './ort.wasm.min.mjs';
const base = new URL('./', import.meta.url).href;
env.wasm.wasmPaths = base;
env.wasm.numThreads = 1;
const rate = 22050,
  windowSize = 43844,
  edge = 15,
  hop = 256,
  step = windowSize - 2 * edge * hop;
const tuning = [64, 59, 55, 50, 45, 40];
const rounded = (t) => Math.round(t * 1000) / 1000;
const progress = (percent, message) => self.postMessage({ percent, message });

// Minimize stretches while keeping the strongest notes on separate strings.
function fingering(group, previous) {
  let paths = [{ cost: 0, notes: [], frets: [], used: 0 }];
  for (const [midi, strength] of [...group].sort((a, b) => b[1] - a[1]).slice(0, 6)) {
    const next = [];
    for (const p of paths) {
      next.push({ ...p, cost: p.cost + 8 + 18 * strength });
      for (let i = 0; i < tuning.length; i++) {
        const fret = midi - tuning[i];
        if (fret < 0 || fret > 24 || p.used & (1 << i)) continue;
        const frets = fret ? [...p.frets, fret] : p.frets;
        const reach = frets.length ? Math.max(...frets) - Math.min(...frets) : 0;
        const travel = fret ? 0.12 * fret + 0.24 * Math.abs(fret - previous) : 0;
        const cost = p.cost + travel + 2.2 * Math.max(0, reach - 4) ** 2 + 0.12 * reach;
        next.push({ cost, notes: [...p.notes, [i + 1, fret]], frets, used: p.used | (1 << i) });
      }
    }
    paths = next.sort((a, b) => a.cost - b.cost).slice(0, 48);
  }
  return paths[0];
}

function toEvents(groups, duration) {
  const events = [];
  let previous = 3;
  for (const { time, pitches } of groups) {
    const { notes, frets } = fingering(pitches, previous);
    if (!notes.length) continue;
    if (frets.length) previous = frets.reduce((a, b) => a + b, 0) / frets.length;
    const last = events.at(-1);
    if (last) last.end = Math.min(time, last.end);
    events.push({
      time,
      end: Math.min(duration, rounded(time + 0.78)),
      notes: notes.sort((a, b) => b[0] - a[0]),
    });
  }
  if (!events.length) throw Error('沒有辨識到吉他音高，請改用清楚的獨奏錄音。');
  return events;
}

async function guitar(samples, duration, singing) {
  const session = await InferenceSession.create(base + 'nmp.onnx', {
    executionProviders: ['wasm'],
  });
  const noteName = 'StatefulPartitionedCall:1',
    onsetName = 'StatefulPartitionedCall:2';
  const last = new Float32Array(88),
    starts = new Float64Array(88).fill(-1);
  const groups = [],
    input = new Float32Array(windowSize);
  const count = Math.ceil(samples.length / step);
  try {
    for (let index = 0; index < count; index++) {
      const offset = index * step,
        begin = offset - edge * hop;
      input.fill(0);
      input.set(samples.subarray(Math.max(0, begin), begin + windowSize), Math.max(0, -begin));
      const result = await session.run(
        {
          [session.inputNames[0]]: new Tensor('float32', input, [1, windowSize, 1]),
        },
        [noteName, onsetName],
      );
      const note = result[noteName].data,
        onset = result[onsetName].data;
      // Discard both padded edges and join overlapping windows in audio time.
      for (let frame = edge; frame < 172 - edge; frame++) {
        const t = (offset + (frame - edge) * hop) / rate;
        if (t > duration - 0.025) break;
        for (let midi = 40; midi <= 88; midi++) {
          const p = midi - 21,
            k = frame * 88 + p,
            energy = note[k];
          const peak = onset[k] > 0.42 && onset[k] >= onset[k - 88] && onset[k] > onset[k + 88];
          const rise = last[p] < 0.36 && energy >= 0.36;
          last[p] = energy;
          if ((!peak && !rise) || energy <= 0.175 || t - starts[p] < 0.09) continue;
          let sustain = 0,
            top = 0,
            prior = 0,
            attack = 0;
          for (let f = 0; f < 8; f++) {
            const v = note[k + 88 * f];
            sustain += v;
            top = Math.max(v, top);
          }
          if (top < 0.35 || sustain / 8 < 0.235) continue;
          for (let f = 1; f <= 5; f++) prior += note[k - 88 * f];
          if (!peak && prior / 5 > 0.29) continue;
          for (let f = -2; f <= 2; f++) attack = Math.max(attack, onset[k + 88 * f]);
          starts[p] = t;
          const time = rounded(t);
          if (!groups.length || time - groups.at(-1).time > 0.052)
            groups.push({ time, pitches: new Map() });
          const pitches = groups.at(-1).pitches;
          pitches.set(midi, Math.max(pitches.get(midi) || 0, 0.65 * top + 0.35 * attack));
        }
      }
      const fraction = (index + 1) / count;
      progress(
        9 + fraction * (singing ? 50 : 83),
        '辨識吉他音高與弦位 · ' + Math.round(fraction * 100) + '%',
      );
    }
  } finally {
    await session.release();
  }
  return toEvents(groups, duration);
}

function waveform(x, duration) {
  const n = Math.min(4000, Math.floor(duration * 35));
  let max = 0;
  const levels = Array.from({ length: n }, (_, i) => {
    const start = Math.floor((x.length * i) / n),
      end = Math.floor((x.length * (i + 1)) / n);
    let sum = 0;
    for (let p = start; p < end; p++) {
      sum += x[p] * x[p];
      max = Math.max(max, Math.abs(x[p]));
    }
    return Math.sqrt(sum / (end - start));
  });
  if (max < 0.0008) throw Error('音軌幾乎無聲，請確認錄音。');
  const ceiling = [...levels].sort((a, b) => a - b)[Math.floor(0.99 * n)] || 0.000001;
  return levels.map((v) => Math.min(100, Math.floor(100 * (v / ceiling) ** 0.72)));
}

async function vocals(x, language) {
  progress(60, '正在載入人聲辨識模型，首次約 44 MB');
  const { pipeline, env: settings } = await import('./transformers.mjs');
  settings.allowRemoteModels = false;
  settings.allowLocalModels = true;
  settings.localModelPath = base;
  settings.backends.onnx.wasm.wasmPaths = base;
  const transcribe = await pipeline('automatic-speech-recognition', 'voice', {
    device: 'wasm',
    dtype: 'q8',
  });
  const lines = [];
  // Bound inference memory even when a student selects a long lesson.
  for (let offset = 0; offset < x.length; offset += rate * 28) {
    const size = Math.min(28 * rate, x.length - offset);
    if (size < rate * 0.35) break;
    const audio = new Float32Array(Math.floor((size * 16000) / rate));
    for (let i = 0; i < audio.length; i++) {
      const pos = offset + (i * rate) / 16000,
        a = Math.floor(pos);
      audio[i] = x[a] + (pos - a) * ((x[a + 1] ?? x[a]) - x[a]);
    }
    progress(
      63 + (30 * offset) / x.length,
      '辨識人聲 · ' + (1 + offset / (28 * rate)) + ' / ' + Math.ceil(x.length / (28 * rate)),
    );
    const result = await transcribe(audio, {
      language,
      task: 'transcribe',
      return_timestamps: true,
    });
    const chunks = result.chunks?.length ? result.chunks : [result];
    for (const { text } of chunks) {
      const line = text.trim();
      if (line && !/^[\s♪♫🎶🎵]+$/u.test(line)) lines.push(line);
    }
  }
  return lines.join('\n');
}

self.onmessage = async ({ data: { samples, singing, language } }) => {
  try {
    const duration = rounded(samples.length / rate);
    const wave = waveform(samples, duration);
    const events = await guitar(samples, duration, singing);
    let lyrics = '',
      warning = '';
    if (singing) {
      try {
        lyrics = await vocals(samples, language);
        if (!lyrics) warning = '沒有聽到清楚的人聲，可手動加入歌詞再下載。';
      } catch (e) {
        console.warn(e.message);
        warning = '人聲模型暫時無法使用，已完成曲譜，可手動加入歌詞。';
      }
    }
    self.postMessage({ result: { events, duration, wave, lyrics, warning } });
  } catch (e) {
    console.warn(e.message);
    self.postMessage({
      error: /[\u4e00-\u9fff]/.test(e.message)
        ? e.message
        : '無法執行音高辨識，請檢查網路或改用新版 Chrome。',
    });
  }
};
