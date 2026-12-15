/** Hàng thẻ số liệu ở đầu màn. `value` là số backend trả về, frontend chỉ hiển thị. */
export type Stat = { label: string; value: React.ReactNode; note?: React.ReactNode };

export function StatCards({ stats }: { stats: Stat[] }) {
  return (
    <div className="mb-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {stats.map((s) => (
        <div key={s.label} className="rounded-xl border bg-card p-4 shadow-xs">
          <div className="text-xs font-medium tracking-wide text-muted-foreground uppercase">{s.label}</div>
          <div className="mt-2 text-2xl font-semibold tracking-tight tabular-nums">{s.value}</div>
          {s.note ? <div className="mt-1 text-xs text-muted-foreground">{s.note}</div> : null}
        </div>
      ))}
    </div>
  );
}
