// The loupe: one small WebGL2 canvas that redraws the part of the picture under it.
import { SPECTRUM_SIZE, spectrum, type Lens } from "../lib/lenses";

const VERTEX = `#version 300 es
in vec2 position; out vec2 at;
void main() { at = position; gl_Position = vec4(position, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 at; out vec4 colour;
uniform sampler2D photo, errors, bands, heat;
uniform vec2 size;      // picture in pixels
uniform vec2 centre;    // point under the loupe, in pixels
uniform float reach;    // picture pixels from the middle to the rim
uniform int lens;

vec3 pixel(sampler2D s, vec2 p) { return texelFetch(s, ivec2(clamp(floor(p), vec2(0.0), size - 1.0)), 0).rgb; }

void main() {
  float r = length(at);
  if (r > 1.0) discard;
  // Glass bends the view a little near the rim
  vec2 bent = at * (1.0 + 0.10 * pow(r, 6.0));
  vec2 p = centre + vec2(bent.x, -bent.y) * reach;
  bool outside = any(lessThan(p, vec2(0.0))) || any(greaterThanEqual(p, size));
  vec3 c;
  if (lens == 1) {                       // grain: the pixel minus its surroundings
    vec3 sum = vec3(0.0); float total = 0.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
      float w = exp(-float(x * x + y * y) / 3.0);
      sum += w * pixel(photo, p + vec2(x, y)); total += w;
    }
    c = vec3(0.5) + dot(pixel(photo, p) - sum / total, vec3(0.333)) * 7.0;
  } else if (lens == 2) {
    c = texture(bands, at * 0.5 + 0.5).rgb; outside = false;
  } else if (lens == 3) {
    c = pixel(errors, p);
  } else if (lens == 4) {
    vec4 h = texture(heat, p / size);    // r: towards fake, g: towards real, a: inside a face
    float grey = dot(pixel(photo, p), vec3(0.299, 0.587, 0.114));
    c = mix(vec3(grey), mix(vec3(0.84, 0.20, 0.12), vec3(1.0, 0.86, 0.80), grey), h.r);
    c = mix(c, c * 0.35, h.g);
    c = mix(vec3(grey) * 0.6 + 0.3, c, h.a);
  } else {
    c = pixel(photo, p);
  }
  if (outside) c = vec3(0.94, 0.96, 0.957);
  float rim = smoothstep(0.90, 1.0, r);
  c *= 1.0 - 0.38 * rim;
  c += 0.16 * smoothstep(0.12, 0.0, abs(r - 0.93)) * max(0.0, dot(normalize(at + 1e-4), vec2(-0.6, 0.8)));
  colour = vec4(c, 1.0);
}`;

const UNITS = ["photo", "errors", "bands", "heat"] as const;
const ORDER: Lens[] = ["pixels", "noise", "frequency", "error", "model"];

export class Loupe {
  #gl: WebGL2RenderingContext;
  #uniform: Record<string, WebGLUniformLocation | null>;
  #source?: CanvasRenderingContext2D;
  #lastSpectrum = "";

  static supported(): boolean {
    return !!document.createElement("canvas").getContext("webgl2");
  }

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true });
    if (!gl) throw new Error("no WebGL2");
    this.#gl = gl;
    const program = gl.createProgram()!;
    for (const [type, code] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "shader error");
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const position = gl.getAttribLocation(program, "position");
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
    this.#uniform = Object.fromEntries(["size", "centre", "reach", "lens"].map((n) => [n, gl.getUniformLocation(program, n)]));
    UNITS.forEach((name, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      const filter = name === "bands" || name === "heat" ? gl.LINEAR : gl.NEAREST;
      for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, key, value);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      gl.uniform1i(gl.getUniformLocation(program, name), unit);
    });
  }

  #upload(name: (typeof UNITS)[number], source: HTMLCanvasElement): void {
    const gl = this.#gl;
    gl.activeTexture(gl.TEXTURE0 + UNITS.indexOf(name));
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  setPhoto(canvas: HTMLCanvasElement): void {
    this.#source = canvas.getContext("2d", { willReadFrequently: true })!;
    this.#lastSpectrum = "";
    this.#upload("photo", canvas);
  }
  setErrors(canvas: HTMLCanvasElement): void { this.#upload("errors", canvas); }
  setHeat(canvas: HTMLCanvasElement): void { this.#upload("heat", canvas); }

  draw(x: number, y: number, reach: number, lens: Lens): void {
    const gl = this.#gl;
    if (!this.#source) return;
    const { width, height } = this.#source.canvas;
    const key = `${Math.round(x / 4)},${Math.round(y / 4)}`;
    if (lens === "frequency" && key !== this.#lastSpectrum) {
      this.#lastSpectrum = key;
      gl.activeTexture(gl.TEXTURE2);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, SPECTRUM_SIZE, SPECTRUM_SIZE, 0, gl.RGBA, gl.UNSIGNED_BYTE, spectrum(this.#source, x, y));
    }
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.uniform2f(this.#uniform.size, width, height);
    gl.uniform2f(this.#uniform.centre, x, y);
    gl.uniform1f(this.#uniform.reach, reach);
    gl.uniform1i(this.#uniform.lens, ORDER.indexOf(lens));
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
