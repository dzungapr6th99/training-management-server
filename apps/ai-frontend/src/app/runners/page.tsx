import { BookOpen } from "lucide-react";
import { cookies } from "next/headers";
import Link from "next/link";

import { PageHeader } from "@/components/app";
import { api } from "@/lib/api/client";

import { RunnersClient, type RunnerSummary } from "./RunnersClient";

export const dynamic = "force-dynamic";

const backendBase = process.env.BACKEND_URL ?? "http://localhost:8000";

async function loadInitialRunners(cookieHeader: string): Promise<RunnerSummary[]> {
  try {
    const res = await fetch(`${backendBase}/api/runners`, {
      cache: "no-store",
      headers: cookieHeader ? { cookie: cookieHeader } : undefined,
    });
    if (!res.ok) return [];
    return (await res.json()) as RunnerSummary[];
  } catch {
    return [];
  }
}

export default async function RunnersPage() {
  const store = await cookies();
  const cookieHeader = store
    .getAll()
    .map((c) => `${c.name}=${c.value}`)
    .join("; ");
  const [runners, me] = await Promise.all([
    loadInitialRunners(cookieHeader),
    api
      .GET("/api/me", { headers: cookieHeader ? { cookie: cookieHeader } : undefined })
      .catch(() => ({ data: undefined })),
  ]);
  const identity = me.data;
  const canCreateLab = Boolean(identity?.admin);

  return (
    <section className="grid gap-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <PageHeader
          title="GPU Runner"
          subtitle="Quản lý máy GPU gắn với tài khoản của bạn (kiểu self-hosted runner): chạy job ngay khi runner đang trống."
          crumbs={[{ label: "Hệ thống" }, { label: "GPU Runner" }]}
        />
        <Link
          href="/runners/guide"
          data-tour="guide"
          className="inline-flex items-center gap-1.5 rounded-lg border bg-card px-3 py-2 text-xs font-medium hover:bg-accent"
        >
          <BookOpen className="size-3.5 text-primary" />
          Hướng dẫn cài đặt runner
        </Link>
      </div>
      <div data-tour="list">
        <RunnersClient
          initialRunners={runners}
          currentEmail={identity?.email ?? null}
          canCreateLab={canCreateLab}
        />
      </div>
    </section>
  );
}
