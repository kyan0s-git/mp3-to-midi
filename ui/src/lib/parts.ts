import type { Part } from "./types";

/** Each colour names a part role; the roll is the one place the palette opens up. */
const ROLE_COLORS: Record<string, string> = {
  melody: "#c2410c",
  lead_vocal: "#2f5f8f",
  harmony: "#3b8a85",
  backing_vocal: "#6a9ab8",
  bass: "#a8741a",
  piano: "#3f7d56",
  guitar: "#8c5a3c",
  other: "#6d7686",
  drums: "#8a877f",
};
const HARMONY_SHADES = ["#3b8a85", "#5aa39b", "#7fb8a8", "#9cc7b3"];

export function partColor(p: Part, index: number, all: Part[]): string {
  if (p.role === "harmony" || p.role === "backing_vocal") {
    const k = all.filter((q, i) => i < index && (q.role === "harmony" || q.role === "backing_vocal")).length;
    return HARMONY_SHADES[k % HARMONY_SHADES.length];
  }
  return ROLE_COLORS[p.role] ?? ROLE_COLORS.other;
}

export function roleLabel(role: string): string {
  return (
    {
      melody: "Melody, derived",
      lead_vocal: "Lead vocal",
      harmony: "Harmony",
      backing_vocal: "Backing vocal",
      bass: "Bass",
      piano: "Piano",
      guitar: "Guitar",
      other: "Other instruments",
      drums: "Drums",
    }[role] ?? role
  );
}

/** Marks without hairpins and accents, deduplicated in order: "p mf f". */
export function dynamicsLine(p: Part): string[] {
  const out: string[] = [];
  for (const d of p.dynamics) {
    if (d.text.endsWith(".") || d.text === "sfz") continue;
    if (out[out.length - 1] !== d.text) out.push(d.text);
  }
  return out;
}

export function pitchRange(p: Part): [number, number] | null {
  if (!p.notes.length || p.is_drum) return null;
  let lo = 127;
  let hi = 0;
  for (const n of p.notes) {
    lo = Math.min(lo, n.pitch);
    hi = Math.max(hi, n.pitch);
  }
  return [lo, hi];
}
