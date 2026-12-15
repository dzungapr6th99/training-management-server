import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

import { HfTokenCard } from "./HfTokenCard";
import { ReindexCard } from "./ReindexCard";
import { UsageCard } from "./UsageCard";

/** Cài đặt riêng của người dùng: token Hugging Face (luật ở backend `src/models/user_settings.py`) và công cụ quản trị (admin). */
export const dynamic = "force-dynamic";

export default async function SettingsPage() {
  const [settingsRes, meRes] = await Promise.all([
    api.GET("/api/me/settings").catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } })),
    api.GET("/api/me").catch(() => ({ data: undefined })),
  ]);
  const usageRes = await api.GET("/api/me/usage").catch(() => ({ data: undefined }));
  const isAdmin = Boolean(meRes.data?.admin);
  return (
    <section className="mx-auto grid max-w-3xl gap-6">
      <PageHeader title="Cài đặt" subtitle="Cài đặt của tài khoản bạn." crumbs={[{ label: "Tài khoản" }, { label: "Cài đặt" }]} />
      {settingsRes.data ? <HfTokenCard initial={settingsRes.data.hf_token} /> : <Notice tone="error">{errorMessage(settingsRes.error)}</Notice>}
      {usageRes.data ? <UsageCard usage={usageRes.data} /> : null}
      {isAdmin ? <ReindexCard /> : null}
    </section>
  );
}
