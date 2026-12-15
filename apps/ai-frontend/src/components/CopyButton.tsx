"use client";

import { Check, Copy } from "lucide-react";
import { useState } from "react";

/** Nút icon chép một chuỗi (tên kho, id…); đổi thành dấu ✓ 1,5 giây sau khi chép. */
export function CopyButton({ text, label = "Chép" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      title={copied ? "Đã chép" : `${label}: ${text}`}
      aria-label={copied ? "Đã chép" : label}
      className="grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
      onClick={(e) => {
        e.stopPropagation();
        void navigator.clipboard?.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        });
      }}
    >
      {copied ? <Check className="size-4 text-success" aria-hidden /> : <Copy className="size-4" aria-hidden />}
    </button>
  );
}
