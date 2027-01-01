function random(seed: number): () => number {
  let state = seed * 2654435761;
  return () => {
    state = Math.imul(state ^ (state >>> 15), 2246822519) + 0x9e3779b9;
    return ((state ^ (state >>> 13)) >>> 0) / 4294967296;
  };
}

function smooth(points: number[][]): string {
  return points.reduce((path, [x, y], i) => {
    if (i === 0) return `M${x.toFixed(1)} ${y.toFixed(1)}`;
    const [px, py] = points[i - 1];
    return `${path}Q${px.toFixed(1)} ${py.toFixed(1)} ${((px + x) / 2).toFixed(1)} ${((py + y) / 2).toFixed(1)}`;
  }, "");
}

export function loop(width: number, height: number, seed: number, power = 0.42): string {
  const next = random(seed + 1);
  const start = -2.5 + next() * 0.9;
  const turn = Math.PI * 2 + 0.35 + next() * 0.45;
  const [a, b, c] = [next() * 6, next() * 6, 1 + next() * 2];
  const steps = 44;
  return smooth(Array.from({ length: steps + 1 }, (_, i) => {
    const t = start + (i / steps) * turn;
    const drift = 1 + (i / steps) * 0.02;
    const wobble = 1.6 * Math.sin(t * 2 + a) + c * Math.sin(t * 3 + b);
    const round = (value: number) => Math.sign(value) * Math.abs(value) ** power;
    return [
      width / 2 + (width / 2 + wobble) * round(Math.cos(t)) * drift,
      height / 2 + (height / 2 + wobble * 0.7) * round(Math.sin(t)) * drift,
    ];
  }));
}

export function underline(width: number, height: number, seed: number): string {
  const next = random(seed + 1);
  const [a, b] = [next() * 6, 1 + next() * 1.4];
  const steps = 16;
  return smooth(Array.from({ length: steps + 1 }, (_, i) => {
    const x = -2 + (i / steps) * (width + 5);
    return [x, height + 1 + b * Math.sin(i / 3 + a) - (i / steps) * 2];
  }));
}
