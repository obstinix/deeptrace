import manifest from "../../public/models/manifest.json";
import pipeline from "../data/pipeline.json";

export const limits = manifest.thresholds;
export const score = 1 / (1 + Math.exp((pipeline.logits[0] - pipeline.logits[1]) / manifest.temperature));
export const outcome = score >= limits.fake_above ? "likely fake" : score < limits.real_below ? "no StyleGAN traces" : "inconclusive";
