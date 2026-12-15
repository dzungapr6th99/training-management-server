"use client";

import { useId } from "react";

/** Logo GraspTransfer (khối hàng + tay gắp) dùng ở rail, ngăn kéo điện thoại và trang giới thiệu. */
export function Logo({ size = 32 }: { size?: number }) {
  // id riêng mỗi logo: rail ẩn trên điện thoại (display:none) thì gradient khai trong đó không dùng được cho logo khác.
  const id = `gt-logo-${useId().replace(/:/g, "")}`;
  return (
    <svg width={size} height={size} viewBox="0 0 26 26" aria-hidden className="shrink-0">
      <defs>
        <linearGradient id={id} x1="0" x2="1">
          <stop offset="0" stopColor="#4a7fd6" />
          <stop offset="1" stopColor="#c9862f" />
        </linearGradient>
      </defs>
      <rect width="26" height="26" rx="8" fill={`url(#${id})`} />
      <rect x="8" y="13.5" width="10" height="6.5" rx="2" fill="#fff" />
      <path d="M9 6.5v4M17 6.5v4M9 6.5h8M13 3.5v3" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" fill="none" />
    </svg>
  );
}
