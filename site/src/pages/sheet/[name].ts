import type { APIRoute } from "astro";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import sharp from "sharp";
import { faces } from "../../lib/sheet";

const SIZES = [168, 336];

interface Wanted { params: { name: string }; props: { file: string; size?: number } }

export const getStaticPaths = (): Wanted[] => faces.flatMap((face): Wanted[] => [
  ...SIZES.map((size) => ({ params: { name: `${face.name}-${size}.webp` }, props: { file: `check/${face.file}`, size } })),
  { params: { name: `${face.name}.jpg` }, props: { file: `check/${face.file}` } },
]).concat({ params: { name: "followed.webp" }, props: { file: "samples/stylegan.jpg", size: 640 } });

export const GET: APIRoute<{ file: string; size?: number }> = async ({ props: { file, size } }) => {
  const picture = await readFile(join(process.cwd(), "public", file));
  const body = size ? await sharp(picture).resize(size, size).sharpen({ sigma: 0.5 }).webp({ quality: size > 200 ? 74 : 78, effort: 6 }).toBuffer() : picture;
  return new Response(new Uint8Array(body), { headers: { "Content-Type": size ? "image/webp" : "image/jpeg" } });
};
