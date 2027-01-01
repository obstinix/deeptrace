import { CROP_SIZE } from "./preprocess";
import type { FaceResult } from "./protocol";

export function facePictures({ crop, cam }: FaceResult): { crop: string; heat: string } {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = CROP_SIZE;
  const context = canvas.getContext("2d")!;
  const pixels = new ImageData(CROP_SIZE, CROP_SIZE);
  for (let i = 0; i < CROP_SIZE * CROP_SIZE; i++) pixels.data.set([crop[i * 3], crop[i * 3 + 1], crop[i * 3 + 2], 255], i * 4);
  context.putImageData(pixels, 0, 0);
  const plain = canvas.toDataURL("image/jpeg", 0.9);
  const side = Math.sqrt(cam.length);
  const top = Math.max(...Array.from(cam, Math.abs), 1e-6);
  const cells = new ImageData(side, side);
  cam.forEach((v, i) => cells.data.set(v > 0 ? [224, 42, 20, (v / top) * 190] : [10, 12, 30, (-v / top) * 190], i * 4));
  const small = document.createElement("canvas");
  small.width = small.height = side;
  small.getContext("2d")!.putImageData(cells, 0, 0);
  context.imageSmoothingEnabled = true;
  context.drawImage(small, 0, 0, CROP_SIZE, CROP_SIZE);
  return { crop: plain, heat: canvas.toDataURL("image/jpeg", 0.9) };
}
