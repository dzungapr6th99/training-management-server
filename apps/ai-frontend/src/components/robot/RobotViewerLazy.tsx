"use client";

import dynamic from "next/dynamic";

import type { ViewerJoint } from "./RobotViewer";

/** three.js cần `window`: chỉ tải trình xem ở trình duyệt, không render phía server. */
const Viewer = dynamic(() => import("./RobotViewer").then((m) => m.RobotViewer), {
  ssr: false,
  loading: () => (
    <div className="grid min-h-[26rem] place-items-center rounded-xl border bg-[#10151c] text-sm text-white/60">
      Đang tải trình xem 3D…
    </div>
  ),
});

export function RobotViewerLazy(props: { robotId: string; urdfPath: string; joints: ViewerJoint[] }) {
  return <Viewer {...props} />;
}
