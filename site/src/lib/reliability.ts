import summary from "../../../reports/summary.json";
import type { Reliability, Share } from "./exhibit";

interface Measured { recall: number; false_positive_rate: number; balanced_accuracy: number }
interface Model { title: string; test?: Measured; unseen?: Measured }

export const models = summary.models as unknown as Record<string, Model>;
export const main = models.efficientnet_b0;
const shares = (measured?: Measured): Share | null => (measured ? { caught: measured.recall, wronglyFlagged: measured.false_positive_rate } : null);
export const reliability: Reliability = { trainedOn: shares(main.test), neverSeen: shares(main.unseen) };
