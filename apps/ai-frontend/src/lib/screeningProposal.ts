export type ScreeningProposal = {
  model: string;
  version?: string;
  suites?: string[];
  trials?: number;
  threshold?: number;
  href: string;
};

export function parseScreeningProposal(href: unknown): ScreeningProposal | null {
  if (typeof href !== "string" || !href.startsWith("/validate/noise-dev?") || !href.endsWith("#run-h")) return null;
  const incoming = new URLSearchParams(href.slice("/validate/noise-dev?".length, -"#run-h".length));
  const model = incoming.get("model");
  if (!model) return null;
  const version = incoming.get("version") ?? undefined;
  const suites = incoming.has("suites") ? incoming.get("suites")!.split(",").filter(Boolean) : undefined;
  const trials = incoming.has("trials") ? Number(incoming.get("trials")) : undefined;
  const threshold = incoming.has("thr") ? Number(incoming.get("thr")) : undefined;
  if (version && !/^v\d+$/.test(version)) return null;
  if (suites?.some((suite) => !/^[ECFB]\d{1,2}$/.test(suite))) return null;
  if (trials !== undefined && (!Number.isInteger(trials) || trials < 1 || trials > 100)) return null;
  if (threshold !== undefined && !(threshold > 0 && threshold < 1)) return null;
  const query = new URLSearchParams({ model });
  if (version) query.set("version", version);
  if (suites) query.set("suites", suites.join(","));
  if (trials !== undefined) query.set("trials", String(trials));
  if (threshold !== undefined) query.set("thr", String(threshold));
  return { model, version, suites, trials, threshold, href: "/validate/noise-dev?" + query + "#run-h" };
}
