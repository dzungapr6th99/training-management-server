import { cookies } from "next/headers";

import { PageHeader } from "@/components/app";
import { api } from "@/lib/api/client";

import { AccountsClient, type AccountSummary } from "./AccountsClient";
import { GroupsPanel } from "./GroupsPanel";

export const dynamic = "force-dynamic";

const backendBase = process.env.BACKEND_URL ?? "http://localhost:8000";

async function loadInitialAccounts(cookieHeader: string): Promise<AccountSummary[]> {
  try {
    const res = await fetch(`${backendBase}/api/auth/accounts`, {
      cache: "no-store",
      headers: cookieHeader ? { cookie: cookieHeader } : undefined,
    });
    if (!res.ok) return [];
    return (await res.json()) as AccountSummary[];
  } catch {
    return [];
  }
}

export default async function AccountsPage() {
  const store = await cookies();
  const cookieHeader = store
    .getAll()
    .map((c) => `${c.name}=${c.value}`)
    .join("; ");
  const [accounts, me] = await Promise.all([
    loadInitialAccounts(cookieHeader),
    api
      .GET("/api/me", { headers: cookieHeader ? { cookie: cookieHeader } : undefined })
      .catch(() => ({ data: undefined })),
  ]);
  const identity = me.data;
  const isAdmin = Boolean(identity?.admin);

  return (
    <section className="grid gap-6">
      <PageHeader
        title="Quản lý tài khoản"
        subtitle="Nhóm quyết định ai xem dữ liệu nào và ai duyệt checkpoint; người không thuộc nhóm nào chỉ xem dữ liệu public."
        crumbs={[{ label: "Hệ thống" }, { label: "Tài khoản" }]}
      />
      <GroupsPanel isAdmin={isAdmin} />
      <AccountsClient initialAccounts={accounts} isAdmin={isAdmin} />
    </section>
  );
}
