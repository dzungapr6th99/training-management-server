import { ExternalLink } from "lucide-react";

import { CopyButton } from "@/components/CopyButton";
import type { Schema } from "@/lib/api/client";
import { hfUrl } from "@/lib/hfSamples";
import { ROBOT_SOURCE_LABEL, type RobotSource } from "@/lib/robots";

/** Nguồn của robot: "Có sẵn", "Tải lên", hoặc link "Hugging Face" kèm nút chép tên kho đầy đủ (kho@commit). */
export function RobotSourceCell({ kind, record }: { kind: RobotSource; record: Schema<"ImportRecord"> | undefined }) {
  if (kind !== "hf" || !record) return <span>{ROBOT_SOURCE_LABEL[kind]}</span>;
  const full = `${record.repo}@${record.commit}`;
  return (
    <span className="relative z-10 inline-flex items-center gap-1 whitespace-nowrap">
      <a
        href={hfUrl(record.repo)}
        target="_blank"
        rel="noreferrer"
        title={full}
        className="inline-flex min-h-6 items-center gap-1 text-primary no-underline hover:underline"
      >
        Hugging Face
        <ExternalLink className="size-3.5" aria-hidden />
      </a>
      <CopyButton text={full} label="Chép tên kho" />
    </span>
  );
}
