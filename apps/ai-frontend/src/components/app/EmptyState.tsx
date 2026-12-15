/** Màn trống của một danh sách: ảnh minh hoạ kệ trống + một câu báo. Viền đứt khi đứng riêng (`framed`),
 * bỏ viền khi đã nằm trong một khung có viền sẵn. */
export function EmptyState({
  children,
  framed = true,
  image = "/images/all-done-shelf.svg",
}: {
  children: React.ReactNode;
  framed?: boolean;
  /** Ảnh minh hoạ (SVG tĩnh trong /public/images); mặc định kệ hàng. */
  image?: string;
}) {
  return (
    <div
      className={`grid justify-items-center gap-2 px-4 py-8 text-center ${framed ? "rounded-2xl border border-dashed" : ""}`}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- ảnh minh hoạ SVG tĩnh */}
      <img src={image} alt="" width={160} height={120} className="h-auto w-40" />
      <p className="m-0 max-w-md text-sm text-pretty text-muted-foreground">{children}</p>
    </div>
  );
}
