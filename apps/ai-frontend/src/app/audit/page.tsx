import { PageHeader } from "@/components/app";

import { type AuditFilters, AuditView } from "./AuditView";

/** Nhật ký thao tác (spec 006): ai làm gì, lúc nào, kết quả; lần vết từ cú bấm tới kết quả của job. */
export const dynamic = "force-dynamic";

export default async function AuditPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const one = (k: string) => (typeof sp[k] === "string" && sp[k] ? (sp[k] as string) : undefined);
  const initial: AuditFilters = { actor: one("actor"), target: one("target"), request_id: one("request_id") };
  return (
    <section>
      <PageHeader
        title="Nhật ký"
        subtitle="Mọi thao tác ghi (ai, việc gì, trên đối tượng nào, kết quả) và các bước của job. Bấm mã request để lần vết."
        crumbs={[{ label: "Nhật ký" }]}
      />
      <AuditView key={JSON.stringify(initial)} initial={initial} />
    </section>
  );
}
